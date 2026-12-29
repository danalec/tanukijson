// SPDX-License-Identifier: AGPL-3.0-only

//! Tier 2 `VenturiStore`: Shredded Stripes (v2/v1), 512-bit Bloom/ZoneMaps,
//! Zero-Copy Bit-Packed Blob Filters, Append-Only Hot Tail, Disk/Mmap & Lazy Cracking.

use super::batch::{
    ColumnBatch, ColumnData, SelectionMask, filter_1bit_words, filter_2bit_words,
    filter_4bit_words, filter_u8_codes,
};
use super::plan::{ColKind, ColSpec, ProjectionPlan};
use super::projector::{ProjectorConfig, project_ndjson_single_batch, project_ndjson_with_config};
use super::stripe::{
    ColumnDescriptor, DEFAULT_STRIPE_ROWS, DICT_WIDTH_1BIT, DICT_WIDTH_2BIT, DICT_WIDTH_4BIT,
    ENC_RAW, ShredConfig, ShreddedStripe, SparseU64Reader, StripeCatalog, StripeCatalogEntry,
    ZoneMap, encode_column_data,
};
use crate::byte_scan::{is_safe_archive_filename, trim_ndjson_line};
use crate::index_parser::ParserScratch;
use crate::mmap::{BoundedFilePool, read_exact_at, read_extents_coalesced};
#[cfg(any(unix, windows))]
use crate::mmap::{MmapAdvice, MmapBuf};
use crate::tesla::mask::JsonMask;
use crate::tesla::ngram::JsonSig512;
use crate::tesla::pack::crc32_ieee;
use crate::tesla::prefilter::memchr_newline;
use std::borrow::Cow;
use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Error returned by [`VenturiStore`], [`VenturiQuery`], or [`LazyVenturiQuery`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StoreError {
    InvalidData(String),
    InvalidInput(String),
    MissingStripe(String),
    Io(String),
}

impl fmt::Display for StoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidData(m) => write!(f, "invalid venturi store data: {m}"),
            Self::InvalidInput(m) => write!(f, "invalid venturi input: {m}"),
            Self::MissingStripe(name) => write!(f, "missing venturi stripe blob: {name}"),
            Self::Io(m) => write!(f, "venturi store I/O error: {m}"),
        }
    }
}
impl std::error::Error for StoreError {}
impl From<std::io::Error> for StoreError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err.to_string())
    }
}

#[inline]
fn err_data(msg: impl fmt::Display) -> StoreError {
    StoreError::InvalidData(msg.to_string())
}
#[inline]
fn err_in(msg: impl fmt::Display) -> StoreError {
    StoreError::InvalidInput(msg.to_string())
}

pub type GroupSumEntry = (String, i64, usize);

fn validate_stripe_filename(name: &str) -> Result<(), StoreError> {
    if !is_safe_archive_filename(name) {
        return Err(err_data("invalid stripe filename in catalog"));
    }
    Ok(())
}

fn validate_catalog(catalog: &StripeCatalog) -> Result<(), StoreError> {
    let (mut seen_ids, mut seen_names) = (
        HashSet::with_capacity(catalog.stripes.len()),
        HashSet::with_capacity(catalog.stripes.len()),
    );
    for s in &catalog.stripes {
        validate_stripe_filename(&s.filename)?;
        if !seen_ids.insert(s.stripe_id) {
            return Err(err_data(format!(
                "duplicate stripe_id {} in catalog",
                s.stripe_id
            )));
        }
        if !seen_names.insert(s.filename.as_str()) {
            return Err(err_data(format!(
                "duplicate stripe filename {} in catalog",
                s.filename
            )));
        }
    }
    Ok(())
}

fn slice_at<'a>(blob: &'a [u8], offset: u64, len: u64, what: &str) -> Result<&'a [u8], StoreError> {
    let start = usize::try_from(offset).map_err(|_| err_data(format!("{what} offset overflow")))?;
    let size = usize::try_from(len).map_err(|_| err_data(format!("{what} length overflow")))?;
    let end = start
        .checked_add(size)
        .ok_or_else(|| err_data(format!("{what} range overflow")))?;
    blob.get(start..end)
        .ok_or_else(|| err_data(format!("{what} out of bounds")))
}

fn split_non_empty_lines(input: &str) -> Vec<&str> {
    let (bytes, mut lines, mut pos) = (input.as_bytes(), Vec::new(), 0usize);
    while pos < bytes.len() {
        let rel = memchr_newline(&bytes[pos..]).unwrap_or(bytes.len() - pos);
        let trimmed = trim_ndjson_line(&bytes[pos..pos + rel]);
        pos += rel + usize::from(pos + rel < bytes.len());
        if !trimmed.is_empty() {
            // SAFETY: `input` is `&str` and split boundaries only occur at ASCII `\n`/`\r`/` `/`\t`.
            lines.push(unsafe { std::str::from_utf8_unchecked(trimmed) });
        }
    }
    lines
}

fn partition_ndjson_stripes(input: &str, stripe_rows: usize) -> Vec<(usize, usize, usize, u64)> {
    let bytes = input.as_bytes();
    let mut spans = Vec::new();
    let (mut pos, mut cur_start, mut cur_rows, mut cur_raw, mut has_start) =
        (0usize, 0usize, 0usize, 0u64, false);
    while pos < bytes.len() {
        let rel = memchr_newline(&bytes[pos..]).unwrap_or(bytes.len() - pos);
        let line = trim_ndjson_line(&bytes[pos..pos + rel]);
        let next_pos = pos + rel + usize::from(pos + rel < bytes.len());
        if !line.is_empty() {
            if !has_start {
                cur_start = pos;
                has_start = true;
            }
            cur_rows += 1;
            cur_raw += line.len() as u64 + 1;
            if cur_rows >= stripe_rows {
                spans.push((cur_start, next_pos, cur_rows, cur_raw));
                cur_rows = 0;
                cur_raw = 0;
                has_start = false;
            }
        }
        pos = next_pos;
    }
    if cur_rows > 0 {
        spans.push((cur_start, bytes.len(), cur_rows, cur_raw));
    }
    spans
}

fn append_encoded_cracked_columns(
    stripe: &ShreddedStripe,
    row_count: u32,
    blob: &mut Vec<u8>,
    col_buf: &mut Vec<u8>,
    descs: &mut Vec<ColumnDescriptor>,
) {
    let nw = (row_count as usize).div_ceil(64);
    for (ptr, data, val, zm) in &stripe.columns {
        col_buf.clear();
        let (dict_width, encoding_tag) = encode_column_data(data, row_count, val, col_buf);
        let (data_offset, data_len, data_crc32) =
            (blob.len() as u64, col_buf.len() as u64, crc32_ieee(col_buf));
        blob.extend_from_slice(col_buf);
        let (validity_offset, validity_len) = if zm.null_count() == 0 {
            (0, 0)
        } else {
            let v_off = blob.len() as u64;
            for &w in val.iter().take(nw) {
                blob.extend_from_slice(&w.to_le_bytes());
            }
            (v_off, (nw * 8) as u64)
        };
        descs.push(ColumnDescriptor {
            pointer: ptr.clone(),
            kind: data.kind(),
            data_offset,
            data_len,
            data_crc32,
            validity_offset,
            validity_len,
            dict_width,
            encoding_tag,
            zone_map: zm.clone(),
        });
    }
}

fn build_shredded_stripe_encoded(
    stripe_meta: (u32, &str, usize, u64),
    default_plan: Option<&ProjectionPlan>,
    cfg: ShredConfig,
    scratch: &mut ParserScratch,
    plan_batch: &mut Option<ColumnBatch>,
) -> Result<(Vec<u8>, super::stripe::StripeFooter), StoreError> {
    let (sid, slice, rows, raw_bytes) = stripe_meta;
    let stripe = if let (Some(plan), Some(pb)) = (default_plan, plan_batch.as_mut()) {
        let mut cap = None;
        let pcfg = ProjectorConfig {
            batch_rows: rows.max(1),
            ..ProjectorConfig::default()
        };
        project_ndjson_with_config(slice, plan, pcfg, scratch, pb, |b| {
            cap = Some(ShreddedStripe::from_batch(
                sid,
                plan,
                b,
                raw_bytes,
                cfg.build_raw_sig512,
            ));
        })
        .map_err(|e| err_data(e.message))?;
        cap.unwrap_or_else(|| {
            ShreddedStripe::from_batch(
                sid,
                plan,
                &ColumnBatch::with_capacity(plan, 0),
                raw_bytes,
                cfg.build_raw_sig512,
            )
        })
    } else {
        ShreddedStripe::from_ndjson_slice(sid, slice, rows, raw_bytes, cfg, scratch)
            .map_err(|e| err_data(e.message))?
    };
    Ok(stripe.encode())
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VenturiQueryStats {
    pub total_stripes: usize,
    pub pruned_stripes: usize,
    pub hot_tail_rows: usize,
    pub bytes_read: u64,
    pub total_store_raw_bytes: u64,
    pub columns_read: usize,
    pub rows_matched: usize,
    pub catalog_bytes: usize,
}

#[derive(Clone, Debug)]
enum StripeData {
    Empty,
    InMemory(Vec<u8>),
    DiskFile {
        filename: String,
    },
    #[cfg(any(unix, windows))]
    Mmap(Arc<MmapBuf>),
}

#[derive(Clone, Debug)]
enum BackendMode {
    InMemory,
    DiskFile {
        dir: PathBuf,
        pool: Arc<BoundedFilePool>,
        raw_path: Option<PathBuf>,
    },
    #[cfg(any(unix, windows))]
    Mmap,
}

#[derive(Clone, Debug)]
struct StoreBackend {
    mode: BackendMode,
    stripes: Vec<StripeData>,
}

#[derive(Clone, Debug)]
pub struct VenturiStore {
    catalog: StripeCatalog,
    catalog_bytes: Vec<u8>,
    backend: Arc<StoreBackend>,
    raw_source: Option<Vec<u8>>,
    hot_tail: String,
    hot_tail_rows: usize,
    auto_seal_rows: usize,
    stripe_rows: usize,
    shred_cfg: ShredConfig,
    default_plan: Option<ProjectionPlan>,
    verify_crc_on_query: bool,
}

impl Default for VenturiStore {
    fn default() -> Self {
        Self::new()
    }
}

impl VenturiStore {
    pub fn new() -> Self {
        let catalog = StripeCatalog::default();
        let catalog_bytes = catalog.encode();
        Self {
            catalog,
            catalog_bytes,
            backend: Arc::new(StoreBackend {
                mode: BackendMode::InMemory,
                stripes: Vec::new(),
            }),
            raw_source: None,
            hot_tail: String::new(),
            hot_tail_rows: 0,
            auto_seal_rows: 0,
            stripe_rows: DEFAULT_STRIPE_ROWS,
            shred_cfg: ShredConfig::default(),
            default_plan: None,
            verify_crc_on_query: false,
        }
    }

    pub fn with_verify_crc(mut self, verify: bool) -> Self {
        self.verify_crc_on_query = verify;
        self
    }

    pub fn create(
        dir: impl AsRef<Path>,
        plan: Option<ProjectionPlan>,
        cfg: ShredConfig,
    ) -> Result<Self, StoreError> {
        let path = dir.as_ref().to_path_buf();
        fs::create_dir_all(&path)?;
        let mut s = Self::new();
        fs::write(path.join("catalog.tvc"), &s.catalog_bytes)?;
        s.backend = Arc::new(StoreBackend {
            mode: BackendMode::DiskFile {
                dir: path,
                pool: Arc::new(BoundedFilePool::default()),
                raw_path: None,
            },
            stripes: Vec::new(),
        });
        s.shred_cfg = cfg;
        s.default_plan = plan;
        Ok(s)
    }

    fn open_dir(dir: &Path, use_mmap: bool) -> Result<Self, StoreError> {
        let catalog_bytes = fs::read(dir.join("catalog.tvc"))?;
        let catalog = StripeCatalog::decode(&catalog_bytes).map_err(err_data)?;
        validate_catalog(&catalog)?;
        let mut stripes = Vec::with_capacity(catalog.stripes.len());
        for s in &catalog.stripes {
            let full = dir.join(&s.filename);
            let required = !s.columns.is_empty() || s.residual.is_some();
            if full.is_file() {
                if use_mmap {
                    #[cfg(any(unix, windows))]
                    // SAFETY: Caller of `open_mmap` guarantees backing files are immutable while mapped.
                    stripes.push(StripeData::Mmap(Arc::new(unsafe {
                        MmapBuf::open(&full, MmapAdvice::Random)?
                    })));
                    #[cfg(not(any(unix, windows)))]
                    stripes.push(StripeData::DiskFile {
                        filename: s.filename.clone(),
                    });
                } else {
                    stripes.push(StripeData::DiskFile {
                        filename: s.filename.clone(),
                    });
                }
            } else if required {
                return Err(StoreError::MissingStripe(s.filename.clone()));
            } else {
                stripes.push(StripeData::Empty);
            }
        }
        #[cfg(any(unix, windows))]
        let mode = if use_mmap {
            BackendMode::Mmap
        } else {
            BackendMode::DiskFile {
                dir: dir.to_path_buf(),
                pool: Arc::new(BoundedFilePool::default()),
                raw_path: None,
            }
        };
        #[cfg(not(any(unix, windows)))]
        let mode = {
            let _ = use_mmap;
            BackendMode::DiskFile {
                dir: dir.to_path_buf(),
                pool: Arc::new(BoundedFilePool::default()),
                raw_path: None,
            }
        };
        let mut store = Self::new();
        store.catalog = catalog;
        store.catalog_bytes = catalog_bytes;
        store.backend = Arc::new(StoreBackend { mode, stripes });
        Ok(store)
    }

    pub fn open(dir: impl AsRef<Path>) -> Result<Self, StoreError> {
        Self::open_dir(dir.as_ref(), false)
    }

    /// Open a read-only memory-mapped store.
    ///
    /// # Safety
    /// Underlying `.tvs` files in `dir` must not be modified or truncated externally while mapped.
    #[cfg(any(unix, windows))]
    pub unsafe fn open_mmap(dir: impl AsRef<Path>) -> Result<Self, StoreError> {
        Self::open_dir(dir.as_ref(), true)
    }

    pub fn open_lazy_file(
        dir: impl AsRef<Path>,
        raw_path: impl AsRef<Path>,
        cfg: ShredConfig,
    ) -> Result<Self, StoreError> {
        let (dir_path, raw_p) = (dir.as_ref().to_path_buf(), raw_path.as_ref().to_path_buf());
        fs::create_dir_all(&dir_path)?;
        let mut reader = BufReader::with_capacity(64 * 1024, File::open(&raw_p)?);
        let (mut line_buf, mut stripes, mut backend_stripes) =
            (Vec::with_capacity(4096), Vec::new(), Vec::new());
        let (mut pos, mut sid, mut start, mut rows) = (0u64, 0u32, 0u64, 0u32);
        let push_entry = |stripes: &mut Vec<StripeCatalogEntry>,
                          bs: &mut Vec<StripeData>,
                          sid: u32,
                          start: u64,
                          len: u64,
                          rows: u32| {
            stripes.push(StripeCatalogEntry {
                stripe_id: sid,
                filename: format!("stripe_{sid:04}.tvs"),
                row_count: rows,
                raw_bytes: len,
                raw_offset: start,
                raw_len: len,
                columns: Vec::new(),
                residual: None,
            });
            bs.push(StripeData::Empty);
        };
        loop {
            line_buf.clear();
            let n = reader.read_until(b'\n', &mut line_buf)?;
            if n == 0 {
                break;
            }
            if rows == 0 {
                start = pos;
            }
            pos += n as u64;
            if !trim_ndjson_line(line_buf.strip_suffix(b"\n").unwrap_or(&line_buf)).is_empty() {
                rows += 1;
            }
            if rows >= DEFAULT_STRIPE_ROWS as u32 {
                push_entry(
                    &mut stripes,
                    &mut backend_stripes,
                    sid,
                    start,
                    pos - start,
                    rows,
                );
                sid += 1;
                rows = 0;
            }
        }
        if rows > 0 {
            push_entry(
                &mut stripes,
                &mut backend_stripes,
                sid,
                start,
                pos - start,
                rows,
            );
        }
        let catalog = StripeCatalog { stripes };
        let catalog_bytes = catalog.encode();
        fs::write(dir_path.join("catalog.tvc"), &catalog_bytes)?;
        let mut s = Self::new();
        s.catalog = catalog;
        s.catalog_bytes = catalog_bytes;
        s.backend = Arc::new(StoreBackend {
            mode: BackendMode::DiskFile {
                dir: dir_path,
                pool: Arc::new(BoundedFilePool::default()),
                raw_path: Some(raw_p),
            },
            stripes: backend_stripes,
        });
        s.shred_cfg = cfg;
        Ok(s)
    }

    pub fn from_parts(
        catalog_bytes: &[u8],
        mut stripes_map: BTreeMap<String, Vec<u8>>,
        hot_tail: String,
        raw_source: Option<Vec<u8>>,
    ) -> Result<Self, StoreError> {
        let catalog = StripeCatalog::decode(catalog_bytes).map_err(err_data)?;
        validate_catalog(&catalog)?;
        let mut stripes = Vec::with_capacity(catalog.stripes.len());
        for s in &catalog.stripes {
            if let Some(blob) = stripes_map.remove(&s.filename) {
                stripes.push(StripeData::InMemory(blob));
            } else if !s.columns.is_empty() || s.residual.is_some() {
                return Err(StoreError::MissingStripe(s.filename.clone()));
            } else {
                stripes.push(StripeData::Empty);
            }
        }
        let mut st = Self::new();
        st.catalog = catalog;
        st.catalog_bytes = catalog_bytes.to_vec();
        st.backend = Arc::new(StoreBackend {
            mode: BackendMode::InMemory,
            stripes,
        });
        st.raw_source = raw_source;
        st.hot_tail_rows = split_non_empty_lines(&hot_tail).len();
        st.hot_tail = hot_tail;
        Ok(st)
    }

    pub fn open_lazy(raw_ndjson: Vec<u8>) -> Self {
        let (mut stripes, mut pos, mut sid) = (Vec::new(), 0usize, 0u32);
        while pos < raw_ndjson.len() {
            let (start, mut rows) = (pos, 0u32);
            while pos < raw_ndjson.len() && rows < DEFAULT_STRIPE_ROWS as u32 {
                let rel = memchr_newline(&raw_ndjson[pos..]).unwrap_or(raw_ndjson.len() - pos);
                let line = trim_ndjson_line(&raw_ndjson[pos..pos + rel]);
                pos += rel + usize::from(pos + rel < raw_ndjson.len());
                if !line.is_empty() {
                    rows += 1;
                }
            }
            if rows > 0 {
                let len = (pos - start) as u64;
                stripes.push(StripeCatalogEntry {
                    stripe_id: sid,
                    filename: format!("stripe_{sid:04}.tvs"),
                    row_count: rows,
                    raw_bytes: len,
                    raw_offset: start as u64,
                    raw_len: len,
                    columns: Vec::new(),
                    residual: None,
                });
                sid += 1;
            }
        }
        let n = stripes.len();
        let catalog = StripeCatalog { stripes };
        let catalog_bytes = catalog.encode();
        let mut st = Self::new();
        st.catalog = catalog;
        st.catalog_bytes = catalog_bytes;
        st.backend = Arc::new(StoreBackend {
            mode: BackendMode::InMemory,
            stripes: vec![StripeData::Empty; n],
        });
        st.raw_source = Some(raw_ndjson);
        st
    }

    pub fn encode_catalog(&self) -> Vec<u8> {
        self.catalog_bytes.clone()
    }
    #[inline]
    pub fn catalog_bytes(&self) -> &[u8] {
        &self.catalog_bytes
    }
    #[inline]
    pub fn hot_tail(&self) -> &str {
        &self.hot_tail
    }
    pub fn set_stripe_rows(&mut self, rows: usize) {
        self.stripe_rows = rows.max(64);
    }
    pub fn set_shred_config(&mut self, cfg: ShredConfig) {
        self.shred_cfg = cfg;
    }
    pub fn set_auto_seal_rows(&mut self, rows: usize) {
        self.auto_seal_rows = rows;
    }
    pub fn catalog(&self) -> &StripeCatalog {
        &self.catalog
    }
    pub fn catalog_encoded_len(&self) -> usize {
        self.catalog_bytes.len()
    }
    pub fn total_rows(&self) -> u64 {
        self.catalog
            .stripes
            .iter()
            .map(|s| u64::from(s.row_count))
            .sum::<u64>()
            + self.hot_tail_rows as u64
    }
    pub fn hot_tail_rows(&self) -> usize {
        self.hot_tail_rows
    }

    pub fn stripe_blob(&self, stripe_idx: usize) -> Result<Cow<'_, [u8]>, StoreError> {
        let entry = self
            .catalog
            .stripes
            .get(stripe_idx)
            .ok_or_else(|| StoreError::MissingStripe(format!("stripe #{stripe_idx}")))?;
        match self
            .backend
            .stripes
            .get(stripe_idx)
            .ok_or_else(|| StoreError::MissingStripe(entry.filename.clone()))?
        {
            StripeData::InMemory(v) => Ok(Cow::Borrowed(v.as_slice())),
            #[cfg(any(unix, windows))]
            StripeData::Mmap(m) => Ok(Cow::Borrowed(&**m)),
            StripeData::DiskFile { filename } => match &self.backend.mode {
                BackendMode::DiskFile { dir, .. } => Ok(Cow::Owned(fs::read(dir.join(filename))?)),
                _ => Err(StoreError::MissingStripe(filename.clone())),
            },
            StripeData::Empty => Err(StoreError::MissingStripe(entry.filename.clone())),
        }
    }

    fn stripe_slice(&self, stripe_idx: usize) -> Option<&[u8]> {
        match self.backend.stripes.get(stripe_idx)? {
            StripeData::InMemory(v) => Some(v.as_slice()),
            #[cfg(any(unix, windows))]
            StripeData::Mmap(m) => Some(&**m),
            _ => None,
        }
    }

    fn ensure_writable(&self) -> Result<(), StoreError> {
        #[cfg(any(unix, windows))]
        if matches!(self.backend.mode, BackendMode::Mmap) {
            return Err(err_in("cannot mutate a read-only mmap VenturiStore"));
        }
        Ok(())
    }

    fn refresh_and_persist_catalog(&mut self) -> Result<(), StoreError> {
        self.catalog_bytes = self.catalog.encode();
        if let BackendMode::DiskFile { ref dir, .. } = self.backend.mode {
            fs::write(dir.join("catalog.tvc"), &self.catalog_bytes)?;
        }
        Ok(())
    }

    pub fn ingest_ndjson(&mut self, input: &str) -> Result<usize, StoreError> {
        self.ensure_writable()?;
        let spans = partition_ndjson_stripes(input, self.stripe_rows);
        if spans.is_empty() {
            return Ok(0);
        }
        let total_rows: usize = spans.iter().map(|s| s.2).sum();
        let base_id = self.catalog.stripes.last().map_or(0, |s| s.stripe_id + 1);
        let cfg = self.shred_cfg;
        let default_plan = self.default_plan.as_ref();
        let stripe_rows = self.stripe_rows;
        let disk_dir = match &self.backend.mode {
            BackendMode::DiskFile { dir, .. } => Some(dir.clone()),
            _ => None,
        };

        let build_stripe =
            |local_i: usize,
             sc: &mut ParserScratch,
             pb: &mut Option<ColumnBatch>|
             -> Result<(u32, Vec<u8>, super::stripe::StripeFooter), StoreError> {
                let (start, end, rows, raw_bytes) = spans[local_i];
                let sid = base_id + local_i as u32;
                let (bytes, footer) = build_shredded_stripe_encoded(
                    (sid, &input[start..end], rows, raw_bytes),
                    default_plan,
                    cfg,
                    sc,
                    pb,
                )?;
                Ok((sid, bytes, footer))
            };

        let encoded: Vec<(u32, Vec<u8>, super::stripe::StripeFooter)> =
            if spans.len() >= 2 && crate::pool::effective_threads() > 1 {
                let results = crate::pool::global_pool().par_map_indexed(
                    spans.len(),
                    2,
                    &|local_i, tls: &mut Option<(ParserScratch, Option<ColumnBatch>)>| {
                        let (sc, pb) = tls.get_or_insert_with(|| {
                            (
                                ParserScratch::for_tokens(16 * 1024),
                                default_plan.map(|p| ColumnBatch::with_capacity(p, stripe_rows)),
                            )
                        });
                        if let (Some(p), Some(b)) = (default_plan, pb.as_mut()) {
                            b.reconfigure(p, stripe_rows);
                        }
                        build_stripe(local_i, sc, pb)
                    },
                );
                results.into_iter().collect::<Result<Vec<_>, _>>()?
            } else {
                let mut sc = ParserScratch::for_tokens(16 * 1024);
                let mut pb = default_plan.map(|p| ColumnBatch::with_capacity(p, stripe_rows));
                (0..spans.len())
                    .map(|local_i| build_stripe(local_i, &mut sc, &mut pb))
                    .collect::<Result<Vec<_>, _>>()?
            };

        let backend = Arc::make_mut(&mut self.backend);
        for (sid, bytes, footer) in encoded {
            let filename = format!("stripe_{sid:04}.tvs");
            if let Some(ref dir) = disk_dir {
                fs::write(dir.join(&filename), &bytes)?;
                backend.stripes.push(StripeData::DiskFile {
                    filename: filename.clone(),
                });
            } else {
                backend.stripes.push(StripeData::InMemory(bytes));
            }
            self.catalog.stripes.push(StripeCatalogEntry {
                stripe_id: sid,
                filename,
                row_count: footer.row_count,
                raw_bytes: footer.raw_bytes,
                raw_offset: 0,
                raw_len: 0,
                columns: footer.columns,
                residual: Some(footer.residual),
            });
        }
        self.refresh_and_persist_catalog()?;
        Ok(total_rows)
    }

    pub fn append_ndjson(&mut self, lines: &str) -> Result<usize, StoreError> {
        self.ensure_writable()?;
        let added = split_non_empty_lines(lines).len();
        if added == 0 {
            return Ok(0);
        }
        self.hot_tail.push_str(lines);
        if !lines.ends_with('\n') {
            self.hot_tail.push('\n');
        }
        self.hot_tail_rows += added;
        if self.auto_seal_rows > 0 && self.hot_tail_rows >= self.auto_seal_rows {
            self.seal_hot_tail()?;
        }
        Ok(added)
    }

    pub fn seal_hot_tail(&mut self) -> Result<usize, StoreError> {
        self.ensure_writable()?;
        if self.hot_tail.is_empty() {
            self.hot_tail_rows = 0;
            return Ok(0);
        }
        let content = std::mem::take(&mut self.hot_tail);
        self.hot_tail_rows = 0;
        let res = self.ingest_ndjson(&content);
        if res.is_err() {
            self.hot_tail_rows = split_non_empty_lines(&content).len();
            self.hot_tail = content;
        }
        res
    }

    pub fn crack_columns(&mut self, plan: &ProjectionPlan) -> Result<usize, StoreError> {
        self.ensure_writable()?;
        if self.catalog.stripes.is_empty() {
            return Ok(0);
        }
        let disk_info = match &self.backend.mode {
            BackendMode::DiskFile {
                dir,
                pool,
                raw_path,
            } => Some((dir.clone(), Arc::clone(pool), raw_path.clone())),
            _ => None,
        };
        let raw_disk = match (&self.raw_source, &disk_info) {
            (Some(_), _) => None,
            (None, Some((_, pool, Some(p)))) => Some(pool.get_or_open(p)?),
            _ => return Ok(0),
        };
        let existing: Vec<String> = self.catalog.stripes[0]
            .columns
            .iter()
            .map(|c| c.pointer.clone())
            .collect();
        let missing: Vec<ColSpec<'_>> = plan
            .cols()
            .iter()
            .filter(|c| !existing.iter().any(|e| e == &c.pointer))
            .map(|c| ColSpec {
                pointer: c.pointer.as_str(),
                kind: c.kind,
            })
            .collect();
        if missing.is_empty() {
            return Ok(0);
        }
        let sub_plan = ProjectionPlan::compile(&missing).map_err(err_in)?;
        let build_sig = self.shred_cfg.build_raw_sig512;
        let stripe_rows = self.stripe_rows;
        let mut cracked_count = 0usize;

        let encode_entry = |entry: &StripeCatalogEntry,
                            raw_slice: &[u8],
                            scratch: &mut ParserScratch,
                            batch: &mut ColumnBatch,
                            col_buf: &mut Vec<u8>|
         -> Result<(Vec<u8>, Vec<ColumnDescriptor>), StoreError> {
            // Stripes sealed from `hot_tail` have `raw_len == 0` and are already shredded;
            // skip cracking them instead of slicing an empty raw range against `entry.row_count > 0`.
            if entry.raw_len == 0 || raw_slice.is_empty() {
                return Ok((Vec::new(), Vec::new()));
            }
            let slice = std::str::from_utf8(raw_slice).map_err(err_data)?;
            let cfg = ProjectorConfig {
                batch_rows: entry.row_count.max(1) as usize,
                ..ProjectorConfig::default()
            };
            project_ndjson_single_batch(slice, &sub_plan, cfg, scratch, batch)
                .map_err(|e| err_data(e.message))?;
            let stripe = if !batch.is_empty() {
                ShreddedStripe::from_batch(
                    entry.stripe_id,
                    &sub_plan,
                    batch,
                    entry.raw_len,
                    build_sig,
                )
            } else {
                ShreddedStripe::from_batch(
                    entry.stripe_id,
                    &sub_plan,
                    &ColumnBatch::with_capacity(&sub_plan, 0),
                    entry.raw_len,
                    build_sig,
                )
            };
            let (mut chunk_blob, mut descs) =
                (Vec::new(), Vec::with_capacity(stripe.columns.len()));
            append_encoded_cracked_columns(
                &stripe,
                entry.row_count,
                &mut chunk_blob,
                col_buf,
                &mut descs,
            );
            Ok((chunk_blob, descs))
        };

        let encoded: Vec<(Vec<u8>, Vec<ColumnDescriptor>)> = if let Some(ref raw_bytes) =
            self.raw_source
            && self.catalog.stripes.len() >= 2
            && crate::pool::effective_threads() > 1
        {
            let entries_ref = self.catalog.stripes.as_slice();
            let par_results = crate::pool::global_pool().par_map_indexed(
                entries_ref.len(),
                2,
                &|idx, tls: &mut Option<(ParserScratch, ColumnBatch, Vec<u8>)>| {
                    let entry = &entries_ref[idx];
                    validate_stripe_filename(&entry.filename)?;
                    let (scratch, batch, col_buf) = tls.get_or_insert_with(|| {
                        (
                            ParserScratch::for_tokens(16 * 1024),
                            ColumnBatch::with_capacity(&sub_plan, stripe_rows),
                            Vec::new(),
                        )
                    });
                    batch.reconfigure(&sub_plan, stripe_rows);
                    let raw_slice = slice_at(
                        raw_bytes,
                        entry.raw_offset,
                        entry.raw_len,
                        "lazy source slice",
                    )?;
                    encode_entry(entry, raw_slice, scratch, batch, col_buf)
                },
            );
            par_results.into_iter().collect::<Result<Vec<_>, _>>()?
        } else {
            let (mut scratch, mut batch, mut col_buf, mut raw_buf) = (
                ParserScratch::for_tokens(16 * 1024),
                ColumnBatch::with_capacity(&sub_plan, stripe_rows),
                Vec::new(),
                Vec::new(),
            );
            let mut out = Vec::with_capacity(self.catalog.stripes.len());
            for entry in &self.catalog.stripes {
                validate_stripe_filename(&entry.filename)?;
                let raw_slice = if let Some(ref raw_bytes) = self.raw_source {
                    slice_at(
                        raw_bytes,
                        entry.raw_offset,
                        entry.raw_len,
                        "lazy source slice",
                    )?
                } else {
                    let len = usize::try_from(entry.raw_len)
                        .map_err(|_| err_data("lazy source length overflow"))?;
                    raw_buf.resize(len, 0);
                    read_exact_at(raw_disk.as_ref().unwrap(), entry.raw_offset, &mut raw_buf)?;
                    &raw_buf
                };
                out.push(encode_entry(
                    entry,
                    raw_slice,
                    &mut scratch,
                    &mut batch,
                    &mut col_buf,
                )?);
            }
            out
        };

        let backend = Arc::make_mut(&mut self.backend);
        for (idx, ((chunk_blob, descs), entry)) in encoded
            .into_iter()
            .zip(self.catalog.stripes.iter_mut())
            .enumerate()
        {
            let mut disk_blob = None;
            let blob: &mut Vec<u8> = match (&mut backend.stripes[idx], &disk_info) {
                (StripeData::InMemory(v), _) => v,
                (StripeData::Empty, None) => {
                    backend.stripes[idx] = StripeData::InMemory(Vec::new());
                    let StripeData::InMemory(v) = &mut backend.stripes[idx] else {
                        unreachable!()
                    };
                    v
                }
                (StripeData::DiskFile { filename }, Some((dir, _, _))) => {
                    disk_blob = Some(fs::read(dir.join(filename))?);
                    disk_blob.as_mut().unwrap()
                }
                (StripeData::Empty, Some(_)) => {
                    disk_blob = Some(Vec::new());
                    disk_blob.as_mut().unwrap()
                }
                _ => return Err(err_in("cannot crack columns on mmap store")),
            };
            if blob.is_empty() {
                ShreddedStripe::write_header(
                    entry.stripe_id,
                    entry.row_count,
                    entry.raw_bytes,
                    blob,
                );
            }
            let base = blob.len() as u64;
            blob.extend_from_slice(&chunk_blob);
            for mut d in descs {
                d.data_offset += base;
                if d.validity_len > 0 {
                    d.validity_offset += base;
                }
                entry.columns.push(d);
                cracked_count += 1;
            }
            if let (Some(bytes), Some((dir, _, _))) = (disk_blob, &disk_info) {
                fs::write(dir.join(&entry.filename), &bytes)?;
                backend.stripes[idx] = StripeData::DiskFile {
                    filename: entry.filename.clone(),
                };
            }
        }
        self.refresh_and_persist_catalog()?;
        Ok(cracked_count)
    }

    pub fn query(&self) -> VenturiQuery<'_> {
        VenturiQuery {
            store: self,
            predicates: Vec::new(),
            ablate_zonemap: false,
        }
    }
    pub fn query_lazy(&mut self) -> LazyVenturiQuery<'_> {
        LazyVenturiQuery {
            store: self,
            predicates: Vec::new(),
            ablate_zonemap: false,
        }
    }

    /// Stream only the requested projected columns across all stripes (plus `hot_tail`)
    /// without decoding untouched columns.
    #[cfg(any(feature = "graph", feature = "graph-simd"))]
    pub(crate) fn for_each_projected_stripe<F>(
        &self,
        specs: &[(&str, ColKind)],
        mut f: F,
    ) -> Result<(), StoreError>
    where
        F: FnMut(usize, &[ColumnData], &[Vec<u64>]) -> Result<(), StoreError>,
    {
        let mut scratch = Vec::new();
        let mut bytes_read = 0u64;
        let mut cols_read = 0usize;
        for (idx, entry) in self.catalog.stripes.iter().enumerate() {
            if entry.row_count == 0 {
                continue;
            }
            let src = StripeSource::open(self, idx, entry)?;
            let mut col_cache = ColCache::new();
            let mut res_cache = None;
            let (cols, vals) = load_columns_or_residual(
                &src,
                entry,
                specs,
                self.verify_crc_on_query,
                None,
                &mut col_cache,
                &mut res_cache,
                &mut bytes_read,
                &mut cols_read,
                &mut scratch,
            )?;
            f(entry.row_count as usize, &cols, &vals)?;
        }
        if !self.hot_tail.is_empty() {
            let col_specs: Vec<ColSpec<'_>> = specs
                .iter()
                .map(|&(pointer, kind)| ColSpec { pointer, kind })
                .collect();
            let plan = ProjectionPlan::compile(&col_specs).map_err(err_in)?;
            let mut ps = ParserScratch::for_tokens(16 * 1024);
            let mut batch = ColumnBatch::with_capacity(&plan, 4096);
            let mut err_out: Option<StoreError> = None;
            crate::venturi::projector::project_ndjson(
                &self.hot_tail,
                &plan,
                &mut ps,
                &mut batch,
                |b| {
                    if err_out.is_none()
                        && !b.is_empty()
                        && let Err(e) = f(b.len(), &b.cols, &b.validity)
                    {
                        err_out = Some(e);
                    }
                },
            )
            .map_err(|e| StoreError::InvalidInput(e.to_string()))?;
            if let Some(e) = err_out {
                return Err(e);
            }
        }
        Ok(())
    }
}

#[derive(Clone)]
enum Predicate {
    U64Gt(String, u64),
    U64Eq(String, u64),
    U64Between(String, u64, u64),
    I64Gt(String, i64),
    I64Ge(String, i64),
    I64Lt(String, i64),
    I64Eq(String, i64),
    I64Ne(String, i64),
    I64Between(String, i64, i64),
    F64Gt(String, f64),
    F64Lt(String, f64),
    BoolEq(String, bool),
    DictEq(String, String),
    DictNe(String, String),
    RawContains {
        pointer: String,
        sigs: Vec<JsonSig512>,
        mask: Option<JsonMask>,
    },
}

impl Predicate {
    fn pointer(&self) -> &str {
        match self {
            Self::U64Gt(p, _)
            | Self::U64Eq(p, _)
            | Self::U64Between(p, _, _)
            | Self::I64Gt(p, _)
            | Self::I64Ge(p, _)
            | Self::I64Lt(p, _)
            | Self::I64Eq(p, _)
            | Self::I64Ne(p, _)
            | Self::I64Between(p, _, _)
            | Self::F64Gt(p, _)
            | Self::F64Lt(p, _)
            | Self::BoolEq(p, _)
            | Self::DictEq(p, _)
            | Self::DictNe(p, _) => p,
            Self::RawContains { pointer, .. } => pointer,
        }
    }
    fn expected_kind(&self) -> ColKind {
        match self {
            Self::U64Gt(..) | Self::U64Eq(..) | Self::U64Between(..) => ColKind::U64,
            Self::I64Gt(..)
            | Self::I64Ge(..)
            | Self::I64Lt(..)
            | Self::I64Eq(..)
            | Self::I64Ne(..)
            | Self::I64Between(..) => ColKind::I64,
            Self::F64Gt(..) | Self::F64Lt(..) => ColKind::F64,
            Self::BoolEq(..) => ColKind::Bool,
            Self::DictEq(..) | Self::DictNe(..) => ColKind::DictStr,
            Self::RawContains { .. } => ColKind::RawStr,
        }
    }
    fn may_match_zonemap(&self, zm: &ZoneMap, rc: u32) -> bool {
        match self {
            Self::U64Gt(_, t) => zm.may_satisfy_u64_gt(*t, rc),
            Self::U64Eq(_, t) => zm.may_satisfy_u64_eq(*t, rc),
            Self::U64Between(_, lo, hi) => zm.may_satisfy_u64_between(*lo, *hi, rc),
            Self::I64Gt(_, t) => zm.may_satisfy_i64_gt(*t, rc),
            Self::I64Ge(_, t) => zm.may_satisfy_i64_ge(*t, rc),
            Self::I64Lt(_, t) => zm.may_satisfy_i64_lt(*t, rc),
            Self::I64Eq(_, t) => zm.may_satisfy_i64_eq(*t, rc),
            Self::I64Ne(_, t) => zm.may_satisfy_i64_ne(*t, rc),
            Self::I64Between(_, lo, hi) => zm.may_satisfy_i64_between(*lo, *hi, rc),
            Self::F64Gt(_, t) => zm.may_satisfy_f64_gt(*t, rc),
            Self::F64Lt(_, t) => zm.may_satisfy_f64_lt(*t, rc),
            Self::BoolEq(_, b) => zm.may_satisfy_bool_eq(*b),
            Self::DictEq(_, s) => zm.may_satisfy_dict_eq(s),
            Self::DictNe(_, s) => zm.may_satisfy_dict_ne(s, rc),
            Self::RawContains { sigs, .. } => zm.may_satisfy_raw_sigs(sigs, rc),
        }
    }
    fn apply_to_batch(&self, b: &ColumnBatch, col: usize, sel: &mut SelectionMask) {
        match self {
            Self::U64Gt(_, t) => b.filter_u64_gt(col, *t, sel),
            Self::U64Eq(_, t) => b.filter_u64_eq(col, *t, sel),
            Self::U64Between(_, lo, hi) => b.filter_u64_between(col, *lo, *hi, sel),
            Self::I64Gt(_, t) => b.filter_i64_gt(col, *t, sel),
            Self::I64Ge(_, t) => b.filter_i64_ge(col, *t, sel),
            Self::I64Lt(_, t) => b.filter_i64_lt(col, *t, sel),
            Self::I64Eq(_, t) => b.filter_i64_eq(col, *t, sel),
            Self::I64Ne(_, t) => b.filter_i64_ne(col, *t, sel),
            Self::I64Between(_, lo, hi) => b.filter_i64_between(col, *lo, *hi, sel),
            Self::F64Gt(_, t) => b.filter_f64_gt(col, *t, sel),
            Self::F64Lt(_, t) => b.filter_f64_lt(col, *t, sel),
            Self::BoolEq(_, v) => b.filter_bool_eq(col, *v, sel),
            Self::DictEq(_, s) => b.filter_dict_eq(col, s, sel),
            Self::DictNe(_, s) => b.filter_dict_ne(col, s, sel),
            Self::RawContains { mask, .. } => {
                if let Some(m) = mask {
                    b.filter_raw_mask(col, m, sel);
                }
            }
        }
    }
    #[inline(always)]
    fn matches_sparse_num(&self, raw: u64, kind: ColKind) -> Option<bool> {
        Some(match (self, kind) {
            (Self::U64Gt(_, t), ColKind::U64) => raw > *t,
            (Self::U64Gt(_, t), ColKind::I64) => u64::try_from(raw as i64).is_ok_and(|v| v > *t),
            (Self::U64Eq(_, t), ColKind::U64) => raw == *t,
            (Self::U64Eq(_, t), ColKind::I64) => u64::try_from(raw as i64).is_ok_and(|v| v == *t),
            (Self::U64Between(_, lo, hi), ColKind::U64) => raw >= *lo && raw <= *hi,
            (Self::U64Between(_, lo, hi), ColKind::I64) => {
                u64::try_from(raw as i64).is_ok_and(|v| v >= *lo && v <= *hi)
            }
            (Self::I64Gt(_, t), ColKind::I64) => (raw as i64) > *t,
            (Self::I64Gt(_, t), ColKind::U64) => i64::try_from(raw).is_ok_and(|v| v > *t),
            (Self::I64Ge(_, t), ColKind::I64) => (raw as i64) >= *t,
            (Self::I64Ge(_, t), ColKind::U64) => i64::try_from(raw).is_ok_and(|v| v >= *t),
            (Self::I64Lt(_, t), ColKind::I64) => (raw as i64) < *t,
            (Self::I64Lt(_, t), ColKind::U64) => i64::try_from(raw).is_ok_and(|v| v < *t),
            (Self::I64Eq(_, t), ColKind::I64) => (raw as i64) == *t,
            (Self::I64Eq(_, t), ColKind::U64) => i64::try_from(raw).is_ok_and(|v| v == *t),
            (Self::I64Ne(_, t), ColKind::I64) => (raw as i64) != *t,
            (Self::I64Ne(_, t), ColKind::U64) => i64::try_from(raw).is_ok_and(|v| v != *t),
            (Self::I64Between(_, lo, hi), ColKind::I64) => {
                let v = raw as i64;
                v >= *lo && v <= *hi
            }
            (Self::I64Between(_, lo, hi), ColKind::U64) => {
                i64::try_from(raw).is_ok_and(|v| v >= *lo && v <= *hi)
            }
            (Self::F64Gt(_, t), ColKind::F64) => f64::from_bits(raw) > *t,
            (Self::F64Gt(_, t), ColKind::I64) => ((raw as i64) as f64) > *t,
            (Self::F64Gt(_, t), ColKind::U64) => (raw as f64) > *t,
            (Self::F64Lt(_, t), ColKind::F64) => f64::from_bits(raw) < *t,
            (Self::F64Lt(_, t), ColKind::I64) => ((raw as i64) as f64) < *t,
            (Self::F64Lt(_, t), ColKind::U64) => (raw as f64) < *t,
            _ => return None,
        })
    }
}

#[inline(always)]
fn fold_sparse_op(op: QueryOp<'_>, kind: ColKind, raw: u64, acc: &mut QueryAcc) {
    match (op, kind) {
        (
            QueryOp::TopK {
                kind: tk,
                k,
                descending,
                init_floor,
                ..
            },
            col_k,
        ) => {
            acc.seed_top_k_floor(init_floor);
            let ord_opt = match (tk, col_k) {
                (ColKind::U64, ColKind::U64) => Some(raw),
                (ColKind::U64, ColKind::I64) => u64::try_from(raw as i64).ok(),
                (ColKind::I64, ColKind::I64) => Some(crate::bpath_prim::i64_to_ord64(raw as i64)),
                (ColKind::I64, ColKind::U64) => {
                    i64::try_from(raw).ok().map(crate::bpath_prim::i64_to_ord64)
                }
                (ColKind::F64, ColKind::F64) => {
                    let f = f64::from_bits(raw);
                    (!f.is_nan()).then(|| crate::bpath_prim::f64_to_ord64(f))
                }
                (ColKind::F64, ColKind::I64) => {
                    Some(crate::bpath_prim::f64_to_ord64((raw as i64) as f64))
                }
                (ColKind::F64, ColKind::U64) => Some(crate::bpath_prim::f64_to_ord64(raw as f64)),
                _ => None,
            };
            if let Some(o) = ord_opt {
                let key = if descending { o } else { !o };
                acc.top_k_heap.push_top_k_with_floor(
                    k,
                    &mut acc.top_k_has_floor,
                    &mut acc.top_k_floor,
                    key,
                    (),
                );
            }
        }
        (QueryOp::CollectU64(_), ColKind::U64) => crate::bpath_prim::fast_push(&mut acc.u64s, raw),
        (QueryOp::CollectU64(_), ColKind::I64) => {
            if let Ok(v) = u64::try_from(raw as i64) {
                crate::bpath_prim::fast_push(&mut acc.u64s, v);
            }
        }
        (QueryOp::CollectI64(_), ColKind::I64) => {
            crate::bpath_prim::fast_push(&mut acc.i64s, raw as i64);
        }
        (QueryOp::CollectI64(_), ColKind::U64) => {
            if let Ok(v) = i64::try_from(raw) {
                crate::bpath_prim::fast_push(&mut acc.i64s, v);
            }
        }
        (QueryOp::CollectF64(_), ColKind::F64) => {
            crate::bpath_prim::fast_push(&mut acc.f64s, f64::from_bits(raw));
        }
        (QueryOp::CollectF64(_), ColKind::I64) => {
            crate::bpath_prim::fast_push(&mut acc.f64s, (raw as i64) as f64);
        }
        (QueryOp::CollectF64(_), ColKind::U64) => {
            crate::bpath_prim::fast_push(&mut acc.f64s, raw as f64);
        }
        (QueryOp::SumI64(_), ColKind::I64 | ColKind::U64) => {
            acc.sum_i64 = acc.sum_i64.wrapping_add(raw as i64);
        }
        (QueryOp::SumU64(_), ColKind::U64) => acc.sum_u64 = acc.sum_u64.wrapping_add(raw),
        (QueryOp::SumU64(_), ColKind::I64) => {
            if let Ok(v) = u64::try_from(raw as i64) {
                acc.sum_u64 = acc.sum_u64.wrapping_add(v);
            }
        }
        (QueryOp::SumF64(_), ColKind::F64) => acc.sum_f64 += f64::from_bits(raw),
        (QueryOp::SumF64(_), ColKind::I64) => acc.sum_f64 += (raw as i64) as f64,
        (QueryOp::SumF64(_), ColKind::U64) => acc.sum_f64 += raw as f64,
        (QueryOp::MinMaxI64(_), ColKind::I64) => {
            let v = raw as i64;
            merge_mm(&mut acc.mm_i64, Some((v, v)));
        }
        (QueryOp::MinMaxI64(_), ColKind::U64) => {
            if let Ok(v) = i64::try_from(raw) {
                merge_mm(&mut acc.mm_i64, Some((v, v)));
            }
        }
        (QueryOp::MinMaxU64(_), ColKind::U64) => merge_mm(&mut acc.mm_u64, Some((raw, raw))),
        (QueryOp::MinMaxU64(_), ColKind::I64) => {
            if let Ok(v) = u64::try_from(raw as i64) {
                merge_mm(&mut acc.mm_u64, Some((v, v)));
            }
        }
        (QueryOp::MinMaxF64(_), ColKind::F64) => {
            let v = f64::from_bits(raw);
            if !v.is_nan() {
                merge_mm(&mut acc.mm_f64, Some((v, v)));
            }
        }
        (QueryOp::MinMaxF64(_), ColKind::I64) => {
            let v = (raw as i64) as f64;
            merge_mm(&mut acc.mm_f64, Some((v, v)));
        }
        (QueryOp::MinMaxF64(_), ColKind::U64) => {
            let v = raw as f64;
            merge_mm(&mut acc.mm_f64, Some((v, v)));
        }
        _ => {}
    }
}

pub struct VenturiQuery<'a> {
    store: &'a VenturiStore,
    predicates: Vec<Predicate>,
    ablate_zonemap: bool,
}
pub struct LazyVenturiQuery<'a> {
    store: &'a mut VenturiStore,
    predicates: Vec<Predicate>,
    ablate_zonemap: bool,
}

macro_rules! impl_query_builders {
    ($($ty:ty),* $(,)?) => {$(
        impl<'a> $ty {
            pub fn where_u64_gt(mut self, p: &str, v: u64) -> Self { self.predicates.push(Predicate::U64Gt(p.into(), v)); self }
            pub fn where_u64_eq(mut self, p: &str, v: u64) -> Self { self.predicates.push(Predicate::U64Eq(p.into(), v)); self }
            pub fn where_u64_between(mut self, p: &str, lo: u64, hi: u64) -> Self { self.predicates.push(Predicate::U64Between(p.into(), lo, hi)); self }
            pub fn where_i64_gt(mut self, p: &str, v: i64) -> Self { self.predicates.push(Predicate::I64Gt(p.into(), v)); self }
            pub fn where_i64_ge(mut self, p: &str, v: i64) -> Self { self.predicates.push(Predicate::I64Ge(p.into(), v)); self }
            pub fn where_i64_lt(mut self, p: &str, v: i64) -> Self { self.predicates.push(Predicate::I64Lt(p.into(), v)); self }
            pub fn where_i64_eq(mut self, p: &str, v: i64) -> Self { self.predicates.push(Predicate::I64Eq(p.into(), v)); self }
            pub fn where_i64_ne(mut self, p: &str, v: i64) -> Self { self.predicates.push(Predicate::I64Ne(p.into(), v)); self }
            pub fn where_i64_between(mut self, p: &str, lo: i64, hi: i64) -> Self { self.predicates.push(Predicate::I64Between(p.into(), lo, hi)); self }
            pub fn where_f64_gt(mut self, p: &str, v: f64) -> Self { self.predicates.push(Predicate::F64Gt(p.into(), v)); self }
            pub fn where_f64_lt(mut self, p: &str, v: f64) -> Self { self.predicates.push(Predicate::F64Lt(p.into(), v)); self }
            pub fn where_bool_eq(mut self, p: &str, v: bool) -> Self { self.predicates.push(Predicate::BoolEq(p.into(), v)); self }
            pub fn where_dict_eq(mut self, p: &str, v: &str) -> Self { self.predicates.push(Predicate::DictEq(p.into(), v.into())); self }
            pub fn where_dict_ne(mut self, p: &str, v: &str) -> Self { self.predicates.push(Predicate::DictNe(p.into(), v.into())); self }
            pub fn where_raw_contains(mut self, p: &str, sigs: Vec<JsonSig512>, mask: Option<JsonMask>) -> Self {
                self.predicates.push(Predicate::RawContains { pointer: p.into(), sigs, mask }); self
            }
            pub fn ablate_zonemap(mut self, ablate: bool) -> Self { self.ablate_zonemap = ablate; self }
        }
    )*};
}
impl_query_builders!(VenturiQuery<'a>, LazyVenturiQuery<'a>);

#[derive(Clone, Copy)]
enum QueryOp<'t> {
    Count,
    CollectU64(&'t str),
    CollectI64(&'t str),
    CollectF64(&'t str),
    CollectStr(&'t str),
    TopK {
        ptr: &'t str,
        kind: ColKind,
        k: usize,
        descending: bool,
        init_floor: Option<u64>,
    },
    SumI64(&'t str),
    SumU64(&'t str),
    SumF64(&'t str),
    MinMaxI64(&'t str),
    MinMaxU64(&'t str),
    MinMaxF64(&'t str),
    GroupCount(&'t str),
    GroupSumI64(&'t str, &'t str),
    ReconstructRows,
}

impl<'t> QueryOp<'t> {
    #[inline]
    fn target_specs(self) -> crate::bpath_prim::SmallBuf<(&'t str, ColKind), 2> {
        let mut out = crate::bpath_prim::SmallBuf::new();
        match self {
            Self::Count | Self::ReconstructRows => {}
            Self::CollectU64(p) | Self::SumU64(p) | Self::MinMaxU64(p) => {
                out.push((p, ColKind::U64));
            }
            Self::CollectI64(p) | Self::SumI64(p) | Self::MinMaxI64(p) => {
                out.push((p, ColKind::I64));
            }
            Self::CollectF64(p) | Self::SumF64(p) | Self::MinMaxF64(p) => {
                out.push((p, ColKind::F64));
            }
            Self::TopK { ptr, kind, .. } => out.push((ptr, kind)),
            Self::CollectStr(p) => out.push((p, ColKind::RawStr)),
            Self::GroupCount(p) => out.push((p, ColKind::DictStr)),
            Self::GroupSumI64(g, v) => {
                out.push((g, ColKind::DictStr));
                out.push((v, ColKind::I64));
            }
        }
        out
    }
}

#[derive(Default)]
struct QueryAcc {
    u64s: Vec<u64>,
    i64s: Vec<i64>,
    f64s: Vec<f64>,
    strs: Vec<String>,
    top_k_heap: crate::bpath_prim::Heap4<()>,
    top_k_has_floor: bool,
    top_k_floor: u64,
    sum_i64: i64,
    sum_u64: u64,
    sum_f64: f64,
    mm_i64: Option<(i64, i64)>,
    mm_u64: Option<(u64, u64)>,
    mm_f64: Option<(f64, f64)>,
    grp_acc: super::batch::DictGroupAcc,
}

fn merge_mm<T: PartialOrd + Copy>(dst: &mut Option<(T, T)>, src: Option<(T, T)>) {
    if let Some((lo, hi)) = src {
        *dst = Some(match *dst {
            Some((a, b)) => (if a < lo { a } else { lo }, if b > hi { b } else { hi }),
            None => (lo, hi),
        });
    }
}

impl QueryAcc {
    #[inline(always)]
    fn seed_top_k_floor(&mut self, init_floor: Option<u64>) {
        if let Some(fl) = init_floor
            && (!self.top_k_has_floor || fl > self.top_k_floor)
        {
            self.top_k_floor = fl;
            self.top_k_has_floor = true;
        }
    }

    fn fold_batch(
        &mut self,
        batch: &ColumnBatch,
        cols: &[usize],
        sel: &SelectionMask,
        op: QueryOp<'_>,
    ) {
        match op {
            QueryOp::Count | QueryOp::ReconstructRows => {}
            QueryOp::CollectU64(_) => batch.collect_u64(cols[0], sel, &mut self.u64s),
            QueryOp::CollectI64(_) => batch.collect_i64(cols[0], sel, &mut self.i64s),
            QueryOp::CollectF64(_) => batch.collect_f64(cols[0], sel, &mut self.f64s),
            QueryOp::CollectStr(_) => batch.collect_str(cols[0], sel, &mut self.strs),
            QueryOp::TopK {
                kind,
                k,
                descending,
                init_floor,
                ..
            } => {
                self.seed_top_k_floor(init_floor);
                batch.fold_top_k_ord(
                    cols[0],
                    sel,
                    kind,
                    k,
                    descending,
                    &mut self.top_k_has_floor,
                    &mut self.top_k_floor,
                    &mut self.top_k_heap,
                );
            }
            QueryOp::SumI64(_) => {
                self.sum_i64 = self.sum_i64.wrapping_add(batch.sum_i64(cols[0], sel))
            }
            QueryOp::SumU64(_) => {
                self.sum_u64 = self.sum_u64.wrapping_add(batch.sum_u64(cols[0], sel))
            }
            QueryOp::SumF64(_) => self.sum_f64 += batch.sum_f64(cols[0], sel),
            QueryOp::MinMaxI64(_) => merge_mm(&mut self.mm_i64, batch.min_max_i64(cols[0], sel)),
            QueryOp::MinMaxU64(_) => merge_mm(&mut self.mm_u64, batch.min_max_u64(cols[0], sel)),
            QueryOp::MinMaxF64(_) => merge_mm(&mut self.mm_f64, batch.min_max_f64(cols[0], sel)),
            QueryOp::GroupCount(_) => {
                if let ColumnData::DictStr { codes, dict, .. } = &batch.cols[cols[0]] {
                    self.grp_acc.accumulate_count_batch(
                        dict,
                        codes,
                        &sel.words,
                        &batch.validity[cols[0]],
                        batch.len(),
                    );
                }
            }
            QueryOp::GroupSumI64(..) => {
                if let ColumnData::DictStr { codes, dict, .. } = &batch.cols[cols[0]] {
                    self.grp_acc.accumulate_sum_i64_batch(
                        dict,
                        codes,
                        &batch.cols[cols[1]],
                        &sel.words,
                        &batch.validity[cols[0]],
                        &batch.validity[cols[1]],
                        batch.len(),
                    );
                }
            }
        }
    }
    fn merge(&mut self, o: Self) {
        self.u64s.extend(o.u64s);
        self.i64s.extend(o.i64s);
        self.f64s.extend(o.f64s);
        self.strs.extend(o.strs);
        self.sum_i64 = self.sum_i64.wrapping_add(o.sum_i64);
        self.sum_u64 = self.sum_u64.wrapping_add(o.sum_u64);
        self.sum_f64 += o.sum_f64;
        merge_mm(&mut self.mm_i64, o.mm_i64);
        merge_mm(&mut self.mm_u64, o.mm_u64);
        merge_mm(&mut self.mm_f64, o.mm_f64);
        self.grp_acc.merge(o.grp_acc);
    }
}

enum StripeSource<'a> {
    Slice(&'a [u8]),
    Disk(Arc<File>),
}
impl<'a> StripeSource<'a> {
    fn open(
        store: &'a VenturiStore,
        stripe_idx: usize,
        entry: &StripeCatalogEntry,
    ) -> Result<Self, StoreError> {
        if let Some(sl) = store.stripe_slice(stripe_idx) {
            return Ok(Self::Slice(sl));
        }
        match (&store.backend.mode, store.backend.stripes.get(stripe_idx)) {
            (BackendMode::DiskFile { dir, pool, .. }, Some(StripeData::DiskFile { filename })) => {
                Ok(Self::Disk(pool.get_or_open(&dir.join(filename))?))
            }
            _ => Err(StoreError::MissingStripe(entry.filename.clone())),
        }
    }
    fn load_ranges(
        &self,
        ranges: &[(u64, u64, &str)],
        scratch: &mut Vec<u8>,
    ) -> Result<Vec<Cow<'a, [u8]>>, StoreError> {
        match self {
            Self::Slice(blob) => ranges
                .iter()
                .map(|&(o, l, w)| {
                    if l == 0 {
                        Ok(Cow::Borrowed(&[][..]))
                    } else {
                        slice_at(blob, o, l, w).map(Cow::Borrowed)
                    }
                })
                .collect(),
            Self::Disk(file) => {
                let mut out = vec![Cow::Owned(Vec::new()); ranges.len()];
                let mut jobs: Vec<(u64, usize, usize)> = ranges
                    .iter()
                    .enumerate()
                    .filter(|(_, r)| r.1 > 0)
                    .map(|(i, &(o, l, w))| {
                        Ok((
                            o,
                            usize::try_from(l).map_err(|_| err_data(format!("{w} overflow")))?,
                            i,
                        ))
                    })
                    .collect::<Result<Vec<_>, StoreError>>()?;
                if !jobs.is_empty() {
                    jobs.sort_unstable_by_key(|j| (j.0, j.1));
                    let sorted: Vec<(u64, usize)> = jobs.iter().map(|&(o, l, _)| (o, l)).collect();
                    read_extents_coalesced(
                        file,
                        &sorted,
                        4096,
                        4 * 1024 * 1024,
                        scratch,
                        |si, b| {
                            out[jobs[si].2] = Cow::Owned(b.to_vec());
                            Ok(())
                        },
                    )?;
                }
                Ok(out)
            }
        }
    }
}

type ColCache = BTreeMap<usize, Arc<(ColumnData, Vec<u64>)>>;

#[allow(clippy::too_many_arguments)]
fn load_columns_or_residual(
    src: &StripeSource<'_>,
    entry: &StripeCatalogEntry,
    specs: &[(&str, ColKind)],
    verify_crc: bool,
    cache_targets: Option<&[(&str, ColKind)]>,
    col_cache: &mut ColCache,
    residual_cache: &mut Option<(Vec<u32>, Vec<u8>)>,
    bytes_read: &mut u64,
    cols_read: &mut usize,
    scratch: &mut Vec<u8>,
) -> Result<(Vec<ColumnData>, Vec<Vec<u64>>), StoreError> {
    let (mut cols, mut vals, mut missing) = (
        Vec::with_capacity(specs.len()),
        Vec::with_capacity(specs.len()),
        Vec::new(),
    );
    for (u_idx, &(ptr, kind)) in specs.iter().enumerate() {
        if let Some(di) = entry.columns.iter().position(|c| c.pointer == ptr) {
            let decoded = if cache_targets.is_none()
                && let Some(hit) = col_cache.remove(&di)
            {
                Arc::unwrap_or_clone(hit)
            } else if let Some(hit) = col_cache.get(&di) {
                (**hit).clone()
            } else {
                let desc = &entry.columns[di];
                let bufs = src.load_ranges(
                    &[
                        (desc.data_offset, desc.data_len, "column data"),
                        (desc.validity_offset, desc.validity_len, "column validity"),
                    ],
                    scratch,
                )?;
                *bytes_read += desc.data_len + desc.validity_len;
                *cols_read += 1;
                let dec = ShreddedStripe::decode_column_from_blob_checked(
                    desc,
                    entry.row_count,
                    &bufs[0],
                    &bufs[1],
                    verify_crc,
                )
                .map_err(err_data)?;
                if cache_targets.is_some_and(|ts| ts.iter().any(|&(tp, _)| tp == ptr)) {
                    col_cache.insert(di, Arc::new(dec.clone()));
                }
                dec
            };
            cols.push(decoded.0);
            vals.push(decoded.1);
        } else {
            let single_plan =
                ProjectionPlan::compile(&[ColSpec { pointer: ptr, kind }]).map_err(err_in)?;
            let mut empty_b = ColumnBatch::with_capacity(&single_plan, entry.row_count as usize);
            for _ in 0..entry.row_count as usize {
                empty_b.push_empty_row();
            }
            cols.push(empty_b.cols.remove(0));
            vals.push(empty_b.validity.remove(0));
            missing.push((u_idx, ColSpec { pointer: ptr, kind }));
        }
    }

    if !missing.is_empty() {
        if residual_cache.is_none() {
            let res = if let Some(ref rd) = entry.residual
                && rd.non_empty_count > 0
                && rd.data_len > 0
            {
                let bufs =
                    src.load_ranges(&[(rd.data_offset, rd.data_len, "residual")], scratch)?;
                *bytes_read += rd.data_len;
                if verify_crc && crc32_ieee(&bufs[0]) != rd.data_crc32 {
                    return Err(err_data("residual crc32 mismatch"));
                }
                let off_bytes = (entry.row_count as usize)
                    .checked_add(1)
                    .and_then(|v| v.checked_mul(4))
                    .ok_or_else(|| err_data("residual offsets overflow"))?;
                if bufs[0].len() < off_bytes {
                    return Err(err_data("residual offsets truncated"));
                }
                let offs: Vec<u32> = bufs[0][..off_bytes]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&c| u32::from_le_bytes(c))
                    .collect();
                let payload = bufs[0][off_bytes..].to_vec();
                if !offs.windows(2).all(|w| w[0] <= w[1])
                    || offs.last().copied().unwrap_or(0) as usize > payload.len()
                {
                    return Err(err_data("residual offsets out of bounds"));
                }
                (offs, payload)
            } else {
                (Vec::new(), Vec::new())
            };
            *residual_cache = Some(res);
        }
        let (offs, payload) = residual_cache.as_ref().unwrap();
        if offs.len() == entry.row_count as usize + 1 && !payload.is_empty() {
            let r_specs: Vec<ColSpec<'_>> = missing.iter().map(|&(_, s)| s).collect();
            let res_plan = ProjectionPlan::compile(&r_specs).map_err(err_in)?;
            let missing_plans: Vec<_> = missing
                .iter()
                .map(|&(u_idx, spec)| {
                    ProjectionPlan::compile(&[spec])
                        .map(|p| (u_idx, spec, p))
                        .map_err(err_in)
                })
                .collect::<Result<_, StoreError>>()?;
            let (mut res_ndjson, mut active_rows) = (
                String::with_capacity(payload.len() + entry.row_count as usize),
                Vec::new(),
            );
            for r in 0..entry.row_count as usize {
                let (s, e) = (offs[r] as usize, offs[r + 1] as usize);
                if e > s {
                    res_ndjson.push_str(
                        std::str::from_utf8(
                            payload
                                .get(s..e)
                                .ok_or_else(|| err_data("residual slice out of bounds"))?,
                        )
                        .map_err(err_data)?,
                    );
                    res_ndjson.push('\n');
                    active_rows.push(r);
                }
            }
            if !active_rows.is_empty() {
                let (mut ps, mut tmp_b, mut cursor) = (
                    ParserScratch::for_slim(16 * 1024),
                    ColumnBatch::with_capacity(&res_plan, active_rows.len()),
                    0usize,
                );
                let rcfg = ProjectorConfig {
                    batch_rows: usize::MAX / 4,
                    ..ProjectorConfig::default()
                };
                project_ndjson_with_config(
                    &res_ndjson,
                    &res_plan,
                    rcfg,
                    &mut ps,
                    &mut tmp_b,
                    |b| {
                        for (sub_i, &(u_idx, spec, ref single_p)) in
                            missing_plans.iter().enumerate()
                        {
                            let mut fb =
                                ColumnBatch::with_capacity(single_p, entry.row_count as usize);
                            for _ in 0..entry.row_count as usize {
                                fb.push_empty_row();
                            }
                            for lr in 0..b.len() {
                                let dr = active_rows[cursor + lr];
                                if b.is_valid(sub_i, lr) {
                                    match spec.kind {
                                        ColKind::U64 => {
                                            if let Some(sl) = b.u64_slice(sub_i) {
                                                fb.set_u64(0, dr, sl[lr]);
                                            }
                                        }
                                        ColKind::I64 => {
                                            if let Some(sl) = b.i64_slice(sub_i) {
                                                fb.set_i64(0, dr, sl[lr]);
                                            }
                                        }
                                        ColKind::F64 => {
                                            if let Some(sl) = b.f64_slice(sub_i) {
                                                fb.set_f64(0, dr, sl[lr]);
                                            }
                                        }
                                        ColKind::Bool => {
                                            if let Some(v) = b.bool_at(sub_i, lr) {
                                                fb.set_bool(0, dr, v);
                                            }
                                        }
                                        ColKind::DictStr => {
                                            if let Some(v) = b.dict_str_at(sub_i, lr) {
                                                fb.set_dict_str(0, dr, v);
                                            }
                                        }
                                        ColKind::RawStr => {
                                            if let Some(v) = b.raw_bytes_at(sub_i, lr) {
                                                fb.set_raw_str(0, dr, v);
                                            }
                                        }
                                    }
                                }
                            }
                            cols[u_idx] = fb.cols.remove(0);
                            vals[u_idx] = fb.validity.remove(0);
                        }
                        cursor += b.len();
                    },
                )
                .map_err(|e| err_data(e.message))?;
            }
        }
    }
    Ok((cols, vals))
}

struct StripeEval {
    matched: usize,
    acc: QueryAcc,
    bytes_read: u64,
    cols_read: usize,
    pruned: bool,
}

macro_rules! def_venturi_query_ops {
    ($($fn_name:ident -> $op:ident : $field:ident : $ret:ty),* $(,)?) => {
        $(pub fn $fn_name(&self, p: &str) -> Result<($ret, VenturiQueryStats), StoreError> {
            let (_, a, s) = self.execute(QueryOp::$op(p))?;
            Ok((a.$field, s))
        })*
    };
}

impl<'a> VenturiQuery<'a> {
    pub fn count(&self) -> Result<(usize, VenturiQueryStats), StoreError> {
        let (m, _, st) = self.execute(QueryOp::Count)?;
        Ok((m, st))
    }
    pub fn reconstruct_rows(&self) -> Result<(Vec<String>, VenturiQueryStats), StoreError> {
        let (_, acc, st) = self.execute(QueryOp::ReconstructRows)?;
        Ok((acc.strs, st))
    }
    def_venturi_query_ops!(
        collect_u64 -> CollectU64 : u64s : Vec<u64>,
        collect_i64 -> CollectI64 : i64s : Vec<i64>,
        collect_f64 -> CollectF64 : f64s : Vec<f64>,
        collect_str -> CollectStr : strs : Vec<String>,
        sum_i64 -> SumI64 : sum_i64 : i64,
        sum_u64 -> SumU64 : sum_u64 : u64,
        sum_f64 -> SumF64 : sum_f64 : f64,
        min_max_i64 -> MinMaxI64 : mm_i64 : Option<(i64, i64)>,
        min_max_u64 -> MinMaxU64 : mm_u64 : Option<(u64, u64)>,
        min_max_f64 -> MinMaxF64 : mm_f64 : Option<(f64, f64)>,
    );
    pub fn group_count(
        &self,
        p: &str,
    ) -> Result<(Vec<(String, usize)>, VenturiQueryStats), StoreError> {
        let (_, a, s) = self.execute(QueryOp::GroupCount(p))?;
        Ok((a.grp_acc.finish_counts(), s))
    }
    pub fn group_sum_i64(
        &self,
        g: &str,
        v: &str,
    ) -> Result<(Vec<GroupSumEntry>, VenturiQueryStats), StoreError> {
        let (_, a, s) = self.execute(QueryOp::GroupSumI64(g, v))?;
        Ok((a.grp_acc.finish_sums(), s))
    }

    /// Return the top-`k` `u64` values (descending when `descending == true`, ascending otherwise)
    /// across all stripes and hot tail using `bpath`'s SoA `Heap4`
    /// with `ZoneMap` bound pruning (`Prune.lean`-style early-stop: stripes whose bound cannot
    /// enter the heap are skipped with 0 bytes read).
    pub fn top_k_u64(
        &self,
        pointer: &str,
        k: usize,
        descending: bool,
    ) -> Result<(Vec<u64>, VenturiQueryStats), StoreError> {
        self.execute_top_k(pointer, ColKind::U64, k, descending)
            .map(|(keys, st)| {
                (
                    keys.into_iter()
                        .map(|o| if descending { o } else { !o })
                        .collect(),
                    st,
                )
            })
    }

    /// Return the top-`k` `i64` values with `ZoneMap` bound pruning + `bpath`'s SoA `Heap4`.
    pub fn top_k_i64(
        &self,
        pointer: &str,
        k: usize,
        descending: bool,
    ) -> Result<(Vec<i64>, VenturiQueryStats), StoreError> {
        self.execute_top_k(pointer, ColKind::I64, k, descending)
            .map(|(keys, st)| {
                (
                    keys.into_iter()
                        .map(|o| crate::bpath_prim::ord64_to_i64(if descending { o } else { !o }))
                        .collect(),
                    st,
                )
            })
    }

    /// Return the top-`k` non-`NaN` `f64` values with `ZoneMap` bound pruning + `bpath`'s
    /// IEEE-754 bijection `f64_to_ord64` + SoA `Heap4`.
    pub fn top_k_f64(
        &self,
        pointer: &str,
        k: usize,
        descending: bool,
    ) -> Result<(Vec<f64>, VenturiQueryStats), StoreError> {
        self.execute_top_k(pointer, ColKind::F64, k, descending)
            .map(|(keys, st)| {
                (
                    keys.into_iter()
                        .map(|o| crate::bpath_prim::ord64_to_f64(if descending { o } else { !o }))
                        .collect(),
                    st,
                )
            })
    }

    fn execute_top_k(
        &self,
        pointer: &str,
        kind: ColKind,
        k: usize,
        descending: bool,
    ) -> Result<(Vec<u64>, VenturiQueryStats), StoreError> {
        let stripes = &self.store.catalog.stripes;
        let total_raw: u64 = stripes.iter().map(|s| s.raw_bytes).sum();
        let mut stats = VenturiQueryStats {
            total_stripes: stripes.len(),
            total_store_raw_bytes: total_raw,
            catalog_bytes: self.store.catalog_bytes.len(),
            ..VenturiQueryStats::default()
        };
        if k == 0 {
            return Ok((Vec::new(), stats));
        }

        // Upper bound from ZoneMap for early termination.
        let stripe_bound = |entry: &StripeCatalogEntry| -> Option<u64> {
            let desc = entry.columns.iter().find(|c| c.pointer == pointer)?;
            if desc.zone_map.null_count() >= entry.row_count {
                return None;
            }
            match (kind, &desc.zone_map) {
                (ColKind::U64, ZoneMap::U64 { min, max, .. }) => {
                    Some(if descending { *max } else { !*min })
                }
                (ColKind::U64, ZoneMap::I64 { min, max, .. }) if *max >= 0 => {
                    let lo = (*min).max(0) as u64;
                    let hi = *max as u64;
                    Some(if descending { hi } else { !lo })
                }
                (ColKind::I64, ZoneMap::I64 { min, max, .. }) => Some(if descending {
                    crate::bpath_prim::i64_to_ord64(*max)
                } else {
                    !crate::bpath_prim::i64_to_ord64(*min)
                }),
                (ColKind::I64, ZoneMap::U64 { min, max, .. }) if *min <= i64::MAX as u64 => {
                    let hi = (*max).min(i64::MAX as u64) as i64;
                    let lo = *min as i64;
                    Some(if descending {
                        crate::bpath_prim::i64_to_ord64(hi)
                    } else {
                        !crate::bpath_prim::i64_to_ord64(lo)
                    })
                }
                (ColKind::F64, ZoneMap::F64 { min, max, .. }) => Some(if descending {
                    crate::bpath_prim::f64_to_ord64(*max)
                } else {
                    !crate::bpath_prim::f64_to_ord64(*min)
                }),
                (ColKind::F64, ZoneMap::I64 { min, max, .. }) => Some(if descending {
                    crate::bpath_prim::f64_to_ord64(*max as f64)
                } else {
                    !crate::bpath_prim::f64_to_ord64(*min as f64)
                }),
                (ColKind::F64, ZoneMap::U64 { min, max, .. }) => Some(if descending {
                    crate::bpath_prim::f64_to_ord64(*max as f64)
                } else {
                    !crate::bpath_prim::f64_to_ord64(*min as f64)
                }),
                _ => None,
            }
        };

        // Order stripes most-promising first so the Heap4 threshold tightens immediately.
        let mut order: Vec<(usize, u64)> = (0..stripes.len())
            .map(|i| (i, stripe_bound(&stripes[i]).unwrap_or(u64::MAX)))
            .collect();
        if !self.ablate_zonemap {
            order.sort_unstable_by_key(|a| std::cmp::Reverse(a.1));
        }

        if !matches!(kind, ColKind::U64 | ColKind::I64 | ColKind::F64) {
            return Ok((Vec::new(), stats));
        }
        let mut heap = crate::bpath_prim::Heap4::<()>::with_capacity(k);
        let (mut has_floor, mut floor) = (false, 0u64);
        let target_specs = {
            let mut sb = crate::bpath_prim::SmallBuf::<(&str, ColKind), 2>::new();
            sb.push((pointer, kind));
            sb
        };
        let mut total_matched = 0usize;

        for (stripe_idx, bound) in order {
            if !self.ablate_zonemap && has_floor && bound < u64::MAX && bound <= floor {
                stats.pruned_stripes += 1;
                continue;
            }
            let op = QueryOp::TopK {
                ptr: pointer,
                kind,
                k,
                descending,
                init_floor: has_floor.then_some(floor),
            };
            let mut ev =
                self.eval_one_stripe(stripe_idx, &stripes[stripe_idx], &target_specs, op)?;
            if ev.pruned {
                stats.pruned_stripes += 1;
                continue;
            }
            total_matched += ev.matched;
            stats.bytes_read += ev.bytes_read;
            stats.columns_read += ev.cols_read;
            while let Some((key, ())) = ev.acc.top_k_heap.pop() {
                heap.push_top_k_with_floor(k, &mut has_floor, &mut floor, key, ());
            }
        }

        if !self.store.hot_tail.is_empty() {
            let ht_str = self.store.hot_tail.as_str();
            let mut specs: Vec<ColSpec<'_>> = Vec::new();
            for p in &self.predicates {
                if !specs.iter().any(|s| s.pointer == p.pointer()) {
                    specs.push(ColSpec {
                        pointer: p.pointer(),
                        kind: p.expected_kind(),
                    });
                }
            }
            if !specs.iter().any(|s| s.pointer == pointer) {
                specs.push(ColSpec { pointer, kind });
            }
            let plan = ProjectionPlan::compile(&specs).map_err(err_in)?;
            let t_col = plan.col_index(pointer).unwrap();
            let (mut sc, mut batch, mut ht_rows) = (
                ParserScratch::for_slim(16 * 1024),
                ColumnBatch::with_capacity(&plan, 2048),
                0usize,
            );
            project_ndjson_with_config(
                ht_str,
                &plan,
                ProjectorConfig::default(),
                &mut sc,
                &mut batch,
                |b| {
                    ht_rows += b.len();
                    let mut sel = b.all_selected();
                    for p in &self.predicates {
                        if let Some(ci) = plan.col_index(p.pointer()) {
                            p.apply_to_batch(b, ci, &mut sel);
                        }
                    }
                    total_matched += sel.count_ones();
                    b.fold_top_k_ord(
                        t_col,
                        &sel,
                        kind,
                        k,
                        descending,
                        &mut has_floor,
                        &mut floor,
                        &mut heap,
                    );
                },
            )
            .map_err(|e| err_data(e.message))?;
            stats.hot_tail_rows = ht_rows;
        }

        let mut out = Vec::with_capacity(heap.len());
        while let Some((key, ())) = heap.pop() {
            out.push(key);
        }
        out.reverse();
        stats.rows_matched = total_matched;
        Ok((out, stats))
    }

    fn metadata_shortcut(&self, entry: &StripeCatalogEntry, op: QueryOp<'_>) -> Option<StripeEval> {
        if self.ablate_zonemap || !self.predicates.is_empty() {
            return None;
        }
        let mut acc = QueryAcc::default();
        if matches!(op, QueryOp::Count) {
            return Some(StripeEval {
                matched: entry.row_count as usize,
                acc,
                bytes_read: 0,
                cols_read: 0,
                pruned: false,
            });
        }
        let desc = match op {
            QueryOp::SumI64(p)
            | QueryOp::SumU64(p)
            | QueryOp::SumF64(p)
            | QueryOp::MinMaxI64(p)
            | QueryOp::MinMaxU64(p)
            | QueryOp::MinMaxF64(p) => entry.columns.iter().find(|c| c.pointer == p)?,
            _ => return None,
        };
        let matched = entry.row_count.saturating_sub(desc.zone_map.null_count()) as usize;
        match (op, &desc.zone_map) {
            (QueryOp::SumI64(_), ZoneMap::I64 { sum_hint, .. }) => acc.sum_i64 = *sum_hint as i64,
            (QueryOp::SumI64(_), ZoneMap::U64 { sum_hint, .. }) => acc.sum_i64 = *sum_hint as i64,
            (QueryOp::SumU64(_), ZoneMap::U64 { sum_hint, .. }) => acc.sum_u64 = *sum_hint as u64,
            (
                QueryOp::SumF64(_),
                ZoneMap::F64 {
                    sum_hint: Some(sum_hint),
                    has_nan: false,
                    ..
                },
            ) => acc.sum_f64 = *sum_hint,
            (
                QueryOp::MinMaxI64(_),
                ZoneMap::I64 {
                    min,
                    max,
                    null_count,
                    ..
                },
            ) => acc.mm_i64 = (*null_count < entry.row_count).then_some((*min, *max)),
            (
                QueryOp::MinMaxI64(_),
                ZoneMap::U64 {
                    min,
                    max,
                    null_count,
                    ..
                },
            ) if *max <= i64::MAX as u64 => {
                acc.mm_i64 = (*null_count < entry.row_count).then_some((*min as i64, *max as i64))
            }
            (
                QueryOp::MinMaxU64(_),
                ZoneMap::U64 {
                    min,
                    max,
                    null_count,
                    ..
                },
            ) => acc.mm_u64 = (*null_count < entry.row_count).then_some((*min, *max)),
            (
                QueryOp::MinMaxU64(_),
                ZoneMap::I64 {
                    min,
                    max,
                    null_count,
                    ..
                },
            ) if *min >= 0 => {
                acc.mm_u64 = (*null_count < entry.row_count).then_some((*min as u64, *max as u64))
            }
            (
                QueryOp::MinMaxF64(_),
                ZoneMap::F64 {
                    min,
                    max,
                    null_count,
                    has_nan: false,
                    ..
                },
            ) => acc.mm_f64 = (*null_count < entry.row_count).then_some((*min, *max)),
            _ => return None,
        }
        Some(StripeEval {
            matched,
            acc,
            bytes_read: 0,
            cols_read: 0,
            pruned: false,
        })
    }

    fn try_fused_1bit_sparse_eval(
        &self,
        stripe_idx: usize,
        entry: &StripeCatalogEntry,
        op: QueryOp<'_>,
        acc: &mut QueryAcc,
    ) -> Result<Option<(usize, u64, usize)>, StoreError> {
        #[cfg(all(
            any(target_arch = "x86_64", target_arch = "x86"),
            target_feature = "sse2"
        ))]
        if crate::detect::bmi2_popcnt() {
            #[target_feature(enable = "bmi1,bmi2,lzcnt,popcnt")]
            unsafe fn run_bmi(
                q: &VenturiQuery<'_>,
                stripe_idx: usize,
                entry: &StripeCatalogEntry,
                op: QueryOp<'_>,
                acc: &mut QueryAcc,
            ) -> Result<Option<(usize, u64, usize)>, StoreError> {
                q.try_fused_1bit_sparse_eval_core(stripe_idx, entry, op, acc)
            }
            return unsafe { run_bmi(self, stripe_idx, entry, op, acc) };
        }
        self.try_fused_1bit_sparse_eval_core(stripe_idx, entry, op, acc)
    }

    #[inline(always)]
    fn try_fused_1bit_sparse_eval_core(
        &self,
        stripe_idx: usize,
        entry: &StripeCatalogEntry,
        op: QueryOp<'_>,
        acc: &mut QueryAcc,
    ) -> Result<Option<(usize, u64, usize)>, StoreError> {
        let blob = match self.store.stripe_slice(stripe_idx) {
            Some(b) => b,
            None => return Ok(None),
        };
        let target_ptr = match op {
            QueryOp::Count => None,
            QueryOp::CollectU64(p)
            | QueryOp::CollectI64(p)
            | QueryOp::CollectF64(p)
            | QueryOp::SumI64(p)
            | QueryOp::SumU64(p)
            | QueryOp::SumF64(p)
            | QueryOp::MinMaxI64(p)
            | QueryOp::MinMaxU64(p)
            | QueryOp::MinMaxF64(p) => Some(p),
            _ => return Ok(None),
        };

        let mut p_opt = None;
        for (pi, p) in self.predicates.iter().enumerate() {
            let (ptr, needle, is_ne) = match p {
                Predicate::DictEq(u, n) => (u.as_str(), n.as_str(), false),
                Predicate::DictNe(u, n) => (u.as_str(), n.as_str(), true),
                _ => continue,
            };
            if let Some(desc) = entry.columns.iter().find(|c| c.pointer == ptr)
                && let ZoneMap::DictStr {
                    dict, null_count, ..
                } = &desc.zone_map
                && desc.dict_width == DICT_WIDTH_1BIT
                && (dict.len() > 1 || *null_count > 0 || self.ablate_zonemap)
                && dict.len() <= 2
                && let Some(code_idx) = dict.iter().position(|d| d == needle)
            {
                p_opt = Some((pi, desc, code_idx == 1, is_ne));
                break;
            }
        }
        let Some((p_idx, p_desc, want_one, is_ne)) = p_opt else {
            return Ok(None);
        };

        let n_rows = entry.row_count as usize;
        let nw = n_rows.div_ceil(64);
        let p_data = slice_at(blob, p_desc.data_offset, p_desc.data_len, "column data")?;
        if p_data.len() < nw * 8 {
            return Err(err_data("dict 1bit column truncated"));
        }
        if self.store.verify_crc_on_query && crc32_ieee(p_data) != p_desc.data_crc32 {
            return Err(err_data("stripe column crc32 mismatch"));
        }
        let p_valid = if p_desc.validity_len > 0 {
            let vb = slice_at(
                blob,
                p_desc.validity_offset,
                p_desc.validity_len,
                "column validity",
            )?;
            if vb.len() < nw * 8 {
                return Err(err_data("column validity truncated"));
            }
            Some(vb.as_chunks::<8>().0)
        } else {
            None
        };

        struct SparseCol<'b> {
            desc: &'b ColumnDescriptor,
            reader: SparseU64Reader<'b>,
            valid: Option<&'b [u8]>,
        }
        fn open_sparse_col<'b>(
            entry: &'b StripeCatalogEntry,
            blob: &'b [u8],
            n_rows: usize,
            verify_crc: bool,
            opened: &mut Vec<(usize, SparseCol<'b>)>,
            ptr: &str,
        ) -> Result<Option<usize>, StoreError> {
            let Some(di) = entry.columns.iter().position(|c| c.pointer == ptr) else {
                return Ok(None);
            };
            if let Some(pos) = opened.iter().position(|&(k, _)| k == di) {
                return Ok(Some(pos));
            }
            let desc = &entry.columns[di];
            if !matches!(desc.kind, ColKind::U64 | ColKind::I64 | ColKind::F64) {
                return Ok(None);
            }
            let d_blob = slice_at(blob, desc.data_offset, desc.data_len, "sparse column")?;
            if verify_crc && crc32_ieee(d_blob) != desc.data_crc32 {
                return Err(err_data("stripe column crc32 mismatch"));
            }
            let Some(reader) = SparseU64Reader::try_parse(d_blob, n_rows, desc.encoding_tag) else {
                return Ok(None);
            };
            let valid = if desc.validity_len > 0 {
                let vb = slice_at(
                    blob,
                    desc.validity_offset,
                    desc.validity_len,
                    "column validity",
                )?;
                if vb.len() < n_rows.div_ceil(64) * 8 {
                    return Err(err_data("column validity truncated"));
                }
                Some(vb)
            } else {
                None
            };
            let pos = opened.len();
            opened.push((
                di,
                SparseCol {
                    desc,
                    reader,
                    valid,
                },
            ));
            Ok(Some(pos))
        }
        let mut opened: Vec<(usize, SparseCol<'_>)> = Vec::new();
        let verify_crc = self.store.verify_crc_on_query;

        let mut def_preds: Vec<(&Predicate, usize)> = Vec::new();
        for (j, p) in self.predicates.iter().enumerate() {
            if j == p_idx {
                continue;
            }
            let Some(ci) =
                open_sparse_col(entry, blob, n_rows, verify_crc, &mut opened, p.pointer())?
            else {
                return Ok(None);
            };
            if p.matches_sparse_num(0, opened[ci].1.desc.kind).is_none() {
                return Ok(None);
            }
            def_preds.push((p, ci));
        }
        let target_ci = if let Some(tp) = target_ptr {
            let Some(ci) = open_sparse_col(entry, blob, n_rows, verify_crc, &mut opened, tp)?
            else {
                return Ok(None);
            };
            Some(ci)
        } else {
            None
        };

        let mut bytes_read = p_desc.data_len + p_desc.validity_len;
        let mut cols_read = 1usize;
        let xor_mask = if want_one ^ is_ne { 0u64 } else { !0u64 };
        let data_chunks = p_data[..nw * 8].as_chunks::<8>().0;
        // Selectivity guard: when evaluating secondary sparse predicates or a target column,
        // verify the 1-bit driver is genuinely sparse (< 6.25% hits) before paying per-row probes;
        // otherwise fall back to the vectorized ColumnBatch path.
        if !opened.is_empty() && n_rows >= 256 {
            let mut est_hits = 0usize;
            for (wi, &dc) in data_chunks.iter().enumerate() {
                let mut w = u64::from_le_bytes(dc) ^ xor_mask;
                if let Some(vc) = p_valid {
                    w &= u64::from_le_bytes(vc[wi]);
                }
                if wi + 1 == nw && (n_rows & 63) != 0 {
                    w &= (1u64 << (n_rows & 63)) - 1;
                }
                est_hits += w.count_ones() as usize;
            }
            if est_hits.saturating_mul(16) >= n_rows {
                return Ok(None);
            }
        }
        let mut matched = 0usize;
        let mut sparse_probes = 0usize;

        for (wi, &dc) in data_chunks.iter().enumerate() {
            let mut w = u64::from_le_bytes(dc) ^ xor_mask;
            if let Some(vc) = p_valid {
                w &= u64::from_le_bytes(vc[wi]);
            }
            if wi + 1 == nw && (n_rows & 63) != 0 {
                w &= (1u64 << (n_rows & 63)) - 1;
            }
            while w != 0 {
                let row = (wi << 6) + (w.trailing_zeros() as usize);
                w &= w.wrapping_sub(1);
                sparse_probes += 1;
                let mut ok = true;
                for &(pred, ci) in &def_preds {
                    let col = &opened[ci].1;
                    if let Some(vb) = col.valid
                        && ((vb[row >> 3] >> (row & 7)) & 1) == 0
                    {
                        ok = false;
                        break;
                    }
                    if !pred
                        .matches_sparse_num(col.reader.get(row), col.desc.kind)
                        .unwrap_or(false)
                    {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    continue;
                }
                matched += 1;
                if let Some(ci) = target_ci {
                    let col = &opened[ci].1;
                    if let Some(vb) = col.valid
                        && ((vb[row >> 3] >> (row & 7)) & 1) == 0
                    {
                        continue;
                    }
                    fold_sparse_op(op, col.desc.kind, col.reader.get(row), acc);
                }
            }
        }

        if sparse_probes > 0 && !opened.is_empty() {
            cols_read += opened.len();
            for (_, sc) in &opened {
                let cell_bytes = (sparse_probes as u64).saturating_mul(8);
                bytes_read += sc.desc.data_len.min(cell_bytes);
                if sc.desc.validity_len > 0 {
                    bytes_read += sc.desc.validity_len.min(sparse_probes as u64);
                }
            }
        }

        Ok(Some((matched, bytes_read, cols_read)))
    }

    fn eval_stripe(
        &self,
        stripe_idx: usize,
        entry: &StripeCatalogEntry,
        target_specs: &[(&str, ColKind)],
        op: QueryOp<'_>,
    ) -> Result<StripeEval, StoreError> {
        let mut acc = QueryAcc::default();
        if let Some((matched, bytes_read, cols_read)) =
            self.try_fused_1bit_sparse_eval(stripe_idx, entry, op, &mut acc)?
        {
            return Ok(StripeEval {
                matched,
                acc,
                bytes_read,
                cols_read,
                pruned: false,
            });
        }

        validate_stripe_filename(&entry.filename)?;
        let src = StripeSource::open(self.store, stripe_idx, entry)?;
        let (mut bytes_read, mut cols_read, mut col_cache, mut residual_cache, mut scratch) =
            (0u64, 0usize, ColCache::new(), None, Vec::new());
        let mut sel = SelectionMask::all(entry.row_count as usize);

        if !self.predicates.is_empty() {
            let n_rows = entry.row_count as usize;
            let mut deferred = Vec::new();
            for p in &self.predicates {
                let dict_dir = match p {
                    Predicate::DictEq(ptr, n) => Some((ptr.as_str(), n.as_str(), false)),
                    Predicate::DictNe(ptr, n) => Some((ptr.as_str(), n.as_str(), true)),
                    _ => None,
                };
                if let Some((ptr, needle, is_ne)) = dict_dir
                    && let Some(desc) = entry.columns.iter().find(|c| c.pointer == ptr)
                    && let ZoneMap::DictStr {
                        dict, null_count, ..
                    } = &desc.zone_map
                    && (matches!(
                        desc.dict_width,
                        DICT_WIDTH_1BIT | DICT_WIDTH_2BIT | DICT_WIDTH_4BIT
                    ) || (desc.dict_width == 1 && desc.encoding_tag == ENC_RAW))
                {
                    let code_opt = dict.iter().position(|d| d == needle);
                    if !self.ablate_zonemap && *null_count == 0 && dict.len() == 1 {
                        if (code_opt.is_some() && is_ne) || (code_opt.is_none() && !is_ne) {
                            sel.reset_none(n_rows);
                            break;
                        }
                        continue;
                    }
                    let Some(code_idx) = code_opt else {
                        if !is_ne {
                            sel.reset_none(n_rows);
                            break;
                        }
                        if desc.validity_len > 0 {
                            let bufs = src.load_ranges(
                                &[(desc.validity_offset, desc.validity_len, "column validity")],
                                &mut scratch,
                            )?;
                            if bufs[0].len() < n_rows.div_ceil(64) * 8 {
                                return Err(err_data("column validity truncated"));
                            }
                            bytes_read += desc.validity_len;
                            for (w, &vc) in sel.words.iter_mut().zip(bufs[0].as_chunks::<8>().0) {
                                *w &= u64::from_le_bytes(vc);
                            }
                        }
                        continue;
                    };
                    let bufs = src.load_ranges(
                        &[
                            (desc.data_offset, desc.data_len, "column data"),
                            (desc.validity_offset, desc.validity_len, "column validity"),
                        ],
                        &mut scratch,
                    )?;
                    bytes_read += desc.data_len + desc.validity_len;
                    if self.store.verify_crc_on_query && crc32_ieee(&bufs[0]) != desc.data_crc32 {
                        return Err(err_data("stripe column crc32 mismatch"));
                    }
                    cols_read += 1;
                    let v_words = if desc.validity_len > 0 {
                        if bufs[1].len() < n_rows.div_ceil(64) * 8 {
                            return Err(err_data("column validity truncated"));
                        }
                        Some(
                            bufs[1]
                                .as_chunks::<8>()
                                .0
                                .iter()
                                .map(|&c| u64::from_le_bytes(c))
                                .collect::<Vec<_>>(),
                        )
                    } else {
                        None
                    };
                    match desc.dict_width {
                        DICT_WIDTH_1BIT => {
                            if bufs[0].len() < n_rows.div_ceil(64) * 8 {
                                return Err(err_data("dict 1bit column truncated"));
                            }
                            filter_1bit_words(
                                &bufs[0],
                                code_idx == 1,
                                is_ne,
                                v_words.as_deref(),
                                &mut sel,
                            );
                        }
                        DICT_WIDTH_2BIT => {
                            if bufs[0].len() < n_rows.div_ceil(4) {
                                return Err(err_data("dict 2bit column truncated"));
                            }
                            filter_2bit_words(
                                &bufs[0],
                                n_rows,
                                code_idx as u8,
                                is_ne,
                                v_words.as_deref(),
                                &mut sel,
                            );
                        }
                        DICT_WIDTH_4BIT => {
                            if bufs[0].len() < n_rows.div_ceil(2) {
                                return Err(err_data("dict 4bit column truncated"));
                            }
                            filter_4bit_words(
                                &bufs[0],
                                n_rows,
                                code_idx as u8,
                                is_ne,
                                v_words.as_deref(),
                                &mut sel,
                            );
                        }
                        _ => {
                            if bufs[0].len() < n_rows {
                                return Err(err_data("dict u8 column truncated"));
                            }
                            filter_u8_codes(
                                &bufs[0],
                                code_idx as u8,
                                is_ne,
                                v_words.as_deref(),
                                &mut sel,
                            );
                        }
                    }
                    if sel.words.iter().all(|&w| w == 0) {
                        break;
                    }
                } else if let Predicate::RawContains {
                    pointer,
                    mask: Some(mask),
                    ..
                } = p
                    && let Some(desc) = entry.columns.iter().find(|c| c.pointer == pointer.as_str())
                    && let ZoneMap::DictStr {
                        dict, null_count, ..
                    } = &desc.zone_map
                    && (matches!(
                        desc.dict_width,
                        DICT_WIDTH_1BIT | DICT_WIDTH_2BIT | DICT_WIDTH_4BIT
                    ) || (desc.dict_width == 1 && desc.encoding_tag == ENC_RAW))
                {
                    // Lower RawContains directly over ZoneMap::DictStr dictionary entries:
                    // avoids unpacking codes and scanning raw strings per row.
                    let mut hit_codes = Vec::new();
                    for (ci, s) in dict.iter().enumerate() {
                        if mask.matches(s.as_bytes()) {
                            hit_codes.push(ci);
                        }
                    }
                    if hit_codes.is_empty() {
                        sel.reset_none(n_rows);
                        break;
                    }
                    if hit_codes.len() == dict.len() && *null_count == 0 {
                        // Every valid dictionary entry matches; skip column reads.
                        continue;
                    }
                    if hit_codes.len() == 1 || hit_codes.len() + 1 == dict.len() {
                        let is_ne = hit_codes.len() > 1;
                        let code_idx = if is_ne {
                            (0..dict.len())
                                .find(|i| !hit_codes.contains(i))
                                .unwrap_or(0)
                        } else {
                            hit_codes[0]
                        };
                        let bufs = src.load_ranges(
                            &[
                                (desc.data_offset, desc.data_len, "column data"),
                                (desc.validity_offset, desc.validity_len, "column validity"),
                            ],
                            &mut scratch,
                        )?;
                        bytes_read += desc.data_len + desc.validity_len;
                        if self.store.verify_crc_on_query && crc32_ieee(&bufs[0]) != desc.data_crc32
                        {
                            return Err(err_data("stripe column crc32 mismatch"));
                        }
                        cols_read += 1;
                        let v_words = if desc.validity_len > 0 {
                            if bufs[1].len() < n_rows.div_ceil(64) * 8 {
                                return Err(err_data("column validity truncated"));
                            }
                            Some(
                                bufs[1]
                                    .as_chunks::<8>()
                                    .0
                                    .iter()
                                    .map(|&c| u64::from_le_bytes(c))
                                    .collect::<Vec<_>>(),
                            )
                        } else {
                            None
                        };
                        match desc.dict_width {
                            DICT_WIDTH_1BIT => {
                                if bufs[0].len() < n_rows.div_ceil(64) * 8 {
                                    return Err(err_data("dict 1bit column truncated"));
                                }
                                filter_1bit_words(
                                    &bufs[0],
                                    code_idx == 1,
                                    is_ne,
                                    v_words.as_deref(),
                                    &mut sel,
                                );
                            }
                            DICT_WIDTH_2BIT => {
                                if bufs[0].len() < n_rows.div_ceil(4) {
                                    return Err(err_data("dict 2bit column truncated"));
                                }
                                filter_2bit_words(
                                    &bufs[0],
                                    n_rows,
                                    code_idx as u8,
                                    is_ne,
                                    v_words.as_deref(),
                                    &mut sel,
                                );
                            }
                            DICT_WIDTH_4BIT => {
                                if bufs[0].len() < n_rows.div_ceil(2) {
                                    return Err(err_data("dict 4bit column truncated"));
                                }
                                filter_4bit_words(
                                    &bufs[0],
                                    n_rows,
                                    code_idx as u8,
                                    is_ne,
                                    v_words.as_deref(),
                                    &mut sel,
                                );
                            }
                            _ => {
                                if bufs[0].len() < n_rows {
                                    return Err(err_data("dict u8 column truncated"));
                                }
                                filter_u8_codes(
                                    &bufs[0],
                                    code_idx as u8,
                                    is_ne,
                                    v_words.as_deref(),
                                    &mut sel,
                                );
                            }
                        }
                        if sel.words.iter().all(|&w| w == 0) {
                            break;
                        }
                    } else {
                        deferred.push(p);
                    }
                } else {
                    deferred.push(p);
                }
            }
            if !deferred.is_empty() && sel.words.iter().any(|&w| w != 0) {
                let mut rem_ptrs: Vec<(&str, ColKind)> = Vec::new();
                for p in &deferred {
                    if !rem_ptrs.iter().any(|&(u, _)| u == p.pointer()) {
                        rem_ptrs.push((p.pointer(), p.expected_kind()));
                    }
                }
                let (l_cols, l_vals) = load_columns_or_residual(
                    &src,
                    entry,
                    &rem_ptrs,
                    self.store.verify_crc_on_query,
                    Some(target_specs),
                    &mut col_cache,
                    &mut residual_cache,
                    &mut bytes_read,
                    &mut cols_read,
                    &mut scratch,
                )?;
                let batch = ColumnBatch::from_parts(n_rows, l_cols, l_vals);
                for p in deferred {
                    let ci = rem_ptrs
                        .iter()
                        .position(|&(u, _)| u == p.pointer())
                        .unwrap();
                    p.apply_to_batch(&batch, ci, &mut sel);
                }
            }
        }

        let matched = sel.count_ones();
        if matched == 0 {
            return Ok(StripeEval {
                matched: 0,
                acc,
                bytes_read,
                cols_read,
                pruned: false,
            });
        }

        let sparse_pos = match op {
            QueryOp::CollectU64(p)
            | QueryOp::CollectI64(p)
            | QueryOp::CollectF64(p)
            | QueryOp::SumI64(p)
            | QueryOp::SumU64(p)
            | QueryOp::SumF64(p)
            | QueryOp::MinMaxI64(p)
            | QueryOp::MinMaxU64(p)
            | QueryOp::MinMaxF64(p) => entry
                .columns
                .iter()
                .position(|c| {
                    c.pointer == p
                        && matches!(c.kind, ColKind::U64 | ColKind::I64 | ColKind::F64)
                        && c.zone_map.null_count() == 0
                        && matched.saturating_mul(32) < (entry.row_count as usize).saturating_mul(8)
                        && (c.encoding_tag == ENC_RAW
                            || self.store.stripe_slice(stripe_idx).is_some())
                })
                .filter(|pos| !col_cache.contains_key(pos)),
            _ => None,
        };

        if matches!(op, QueryOp::ReconstructRows) {
            let blob = self.store.stripe_blob(stripe_idx)?;
            bytes_read += blob.len() as u64;
            let full = ShreddedStripe::decode_full(&blob).map_err(err_data)?;
            acc.strs.reserve(matched);
            for row in sel.iter_selected() {
                if let Some(json) = full.reconstruct_row_json(row) {
                    acc.strs.push(json);
                }
            }
        } else if let Some(sp) = sparse_pos {
            let desc = &entry.columns[sp];
            if desc.encoding_tag == ENC_RAW && self.store.stripe_slice(stripe_idx).is_none() {
                cols_read += 1;
                let ranges: Vec<(u64, u64, &str)> = sel
                    .iter_selected()
                    .map(|r| (desc.data_offset + (r as u64) * 8, 8, "sparse cell"))
                    .collect();
                let cells = src.load_ranges(&ranges, &mut scratch)?;
                bytes_read += (cells.len() as u64) * 8;
                for cell in &cells {
                    let raw = u64::from_le_bytes(cell.as_ref().try_into().unwrap());
                    fold_sparse_op(op, desc.kind, raw, &mut acc);
                }
            } else if let Some(blob) = self.store.stripe_slice(stripe_idx)
                && let d_blob = slice_at(blob, desc.data_offset, desc.data_len, "sparse column")?
                && let Some(reader) =
                    SparseU64Reader::try_parse(d_blob, entry.row_count as usize, desc.encoding_tag)
            {
                if self.store.verify_crc_on_query && crc32_ieee(d_blob) != desc.data_crc32 {
                    return Err(err_data("stripe column crc32 mismatch"));
                }
                cols_read += 1;
                bytes_read += desc.data_len.min((matched as u64).saturating_mul(8));
                for row in sel.iter_selected() {
                    fold_sparse_op(op, desc.kind, reader.get(row), &mut acc);
                }
            } else {
                let (t_cols, t_vals) = load_columns_or_residual(
                    &src,
                    entry,
                    target_specs,
                    self.store.verify_crc_on_query,
                    None,
                    &mut col_cache,
                    &mut residual_cache,
                    &mut bytes_read,
                    &mut cols_read,
                    &mut scratch,
                )?;
                let batch = ColumnBatch::from_parts(entry.row_count as usize, t_cols, t_vals);
                acc.fold_batch(&batch, &[0, 1][..target_specs.len()], &sel, op);
            }
        } else if !matches!(op, QueryOp::Count) {
            let (t_cols, t_vals) = load_columns_or_residual(
                &src,
                entry,
                target_specs,
                self.store.verify_crc_on_query,
                None,
                &mut col_cache,
                &mut residual_cache,
                &mut bytes_read,
                &mut cols_read,
                &mut scratch,
            )?;
            let batch = ColumnBatch::from_parts(entry.row_count as usize, t_cols, t_vals);
            acc.fold_batch(&batch, &[0, 1][..target_specs.len()], &sel, op);
        }

        Ok(StripeEval {
            matched,
            acc,
            bytes_read,
            cols_read,
            pruned: false,
        })
    }

    fn eval_one_stripe(
        &self,
        stripe_idx: usize,
        entry: &StripeCatalogEntry,
        target_specs: &[(&str, ColKind)],
        op: QueryOp<'_>,
    ) -> Result<StripeEval, StoreError> {
        if !self.ablate_zonemap {
            let pruned = self.predicates.iter().any(|p| {
                if let Some(d) = entry.columns.iter().find(|c| c.pointer == p.pointer()) {
                    !p.may_match_zonemap(&d.zone_map, entry.row_count)
                } else {
                    entry
                        .residual
                        .as_ref()
                        .is_none_or(|r| r.non_empty_count == 0)
                }
            });
            if pruned {
                return Ok(StripeEval {
                    matched: 0,
                    acc: QueryAcc::default(),
                    bytes_read: 0,
                    cols_read: 0,
                    pruned: true,
                });
            }
            if let Some(fast) = self.metadata_shortcut(entry, op) {
                return Ok(fast);
            }
        }
        self.eval_stripe(stripe_idx, entry, target_specs, op)
    }

    fn execute(&self, op: QueryOp<'_>) -> Result<(usize, QueryAcc, VenturiQueryStats), StoreError> {
        let stripes = &self.store.catalog.stripes;
        let total_raw: u64 = stripes.iter().map(|s| s.raw_bytes).sum();
        let mut stats = VenturiQueryStats {
            total_stripes: stripes.len(),
            total_store_raw_bytes: total_raw,
            catalog_bytes: self.store.catalog_bytes.len(),
            ..VenturiQueryStats::default()
        };
        let target_specs = op.target_specs();
        let (mut total_matched, mut acc) = (0usize, QueryAcc::default());
        let use_1t_fused = !self.predicates.is_empty()
            && (stripes.len() <= 64 || crate::pool::effective_threads() <= 1)
            && self.store.stripe_slice(0).is_some()
            && matches!(
                op,
                QueryOp::Count
                    | QueryOp::CollectU64(_)
                    | QueryOp::CollectI64(_)
                    | QueryOp::CollectF64(_)
                    | QueryOp::SumI64(_)
                    | QueryOp::SumU64(_)
                    | QueryOp::SumF64(_)
                    | QueryOp::MinMaxI64(_)
                    | QueryOp::MinMaxU64(_)
                    | QueryOp::MinMaxF64(_)
            )
            && self.predicates.iter().any(|p| {
                matches!(p, Predicate::DictEq(..) | Predicate::DictNe(..))
                    && stripes[0].columns.iter().any(|c| {
                        c.pointer == p.pointer()
                            && matches!(c.zone_map, ZoneMap::DictStr { .. })
                            && c.dict_width == DICT_WIDTH_1BIT
                    })
            });

        if use_1t_fused {
            for (i, e) in stripes.iter().enumerate() {
                if !self.ablate_zonemap {
                    let pruned = self.predicates.iter().any(|p| {
                        if let Some(d) = e.columns.iter().find(|c| c.pointer == p.pointer()) {
                            !p.may_match_zonemap(&d.zone_map, e.row_count)
                        } else {
                            e.residual.as_ref().is_none_or(|r| r.non_empty_count == 0)
                        }
                    });
                    if pruned {
                        stats.pruned_stripes += 1;
                        continue;
                    }
                }
                if let Some((m, br, cr)) = self.try_fused_1bit_sparse_eval(i, e, op, &mut acc)? {
                    total_matched += m;
                    stats.bytes_read += br;
                    stats.columns_read += cr;
                } else {
                    let ev = self.eval_stripe(i, e, &target_specs, op)?;
                    total_matched += ev.matched;
                    stats.bytes_read += ev.bytes_read;
                    stats.columns_read += ev.cols_read;
                    acc.merge(ev.acc);
                }
            }
        } else {
            let evals: Vec<Result<StripeEval, StoreError>> = if stripes.len() >= 2
                && total_raw >= 262_144
            {
                crate::pool::global_pool().par_map_indexed(stripes.len(), 2, &|i, _: &mut ()| {
                    self.eval_one_stripe(i, &stripes[i], &target_specs, op)
                })
            } else {
                stripes
                    .iter()
                    .enumerate()
                    .map(|(i, e)| self.eval_one_stripe(i, e, &target_specs, op))
                    .collect()
            };

            for ev in evals {
                let ev = ev?;
                if ev.pruned {
                    stats.pruned_stripes += 1;
                    continue;
                }
                total_matched += ev.matched;
                stats.bytes_read += ev.bytes_read;
                stats.columns_read += ev.cols_read;
                acc.merge(ev.acc);
            }
        }

        let ht_str = self.store.hot_tail.as_str();
        if self.store.hot_tail_rows > 0 && !ht_str.is_empty() {
            stats.bytes_read += ht_str.len() as u64;
            let mut specs: Vec<ColSpec<'_>> = Vec::new();
            for p in &self.predicates {
                if !specs.iter().any(|s| s.pointer == p.pointer()) {
                    specs.push(ColSpec {
                        pointer: p.pointer(),
                        kind: p.expected_kind(),
                    });
                }
            }
            for &(tp, tk) in &target_specs {
                if !specs.iter().any(|s| s.pointer == tp) {
                    specs.push(ColSpec {
                        pointer: tp,
                        kind: tk,
                    });
                }
            }
            let want_lines = matches!(op, QueryOp::ReconstructRows);
            let ht_lines = want_lines.then(|| split_non_empty_lines(ht_str));
            if specs.is_empty() {
                let ht_rows = ht_lines
                    .as_ref()
                    .map_or_else(|| split_non_empty_lines(ht_str).len(), Vec::len);
                stats.hot_tail_rows = ht_rows;
                total_matched += ht_rows;
                if let Some(lines) = ht_lines {
                    acc.strs.extend(lines.into_iter().map(String::from));
                }
            } else {
                let plan = ProjectionPlan::compile(&specs).map_err(err_in)?;
                let target_cols: Vec<usize> = target_specs
                    .iter()
                    .filter_map(|&(p, _)| plan.col_index(p))
                    .collect();
                let (mut sc, mut batch, mut ht_rows, mut cursor) = (
                    ParserScratch::for_slim(16 * 1024),
                    ColumnBatch::with_capacity(&plan, 2048),
                    0usize,
                    0usize,
                );
                project_ndjson_with_config(
                    ht_str,
                    &plan,
                    ProjectorConfig::default(),
                    &mut sc,
                    &mut batch,
                    |b| {
                        ht_rows += b.len();
                        let mut sel = b.all_selected();
                        for p in &self.predicates {
                            if let Some(ci) = plan.col_index(p.pointer()) {
                                p.apply_to_batch(b, ci, &mut sel);
                            }
                        }
                        total_matched += sel.count_ones();
                        if let Some(ref lines) = ht_lines {
                            for row in sel.iter_selected() {
                                acc.strs.push(String::from(lines[cursor + row]));
                            }
                        } else if target_cols.len() == target_specs.len() {
                            acc.fold_batch(b, &target_cols, &sel, op);
                        }
                        cursor += b.len();
                    },
                )
                .map_err(|e| err_data(e.message))?;
                stats.hot_tail_rows = ht_rows;
            }
        }
        stats.rows_matched = total_matched;
        Ok((total_matched, acc, stats))
    }
}

impl<'a> LazyVenturiQuery<'a> {
    fn crack_and_run<R>(
        self,
        extra: &[(&str, ColKind)],
        run: impl FnOnce(VenturiQuery<'_>) -> Result<R, StoreError>,
    ) -> Result<R, StoreError> {
        let mut specs: Vec<ColSpec<'_>> = Vec::new();
        for p in &self.predicates {
            if !specs.iter().any(|s| s.pointer == p.pointer()) {
                specs.push(ColSpec {
                    pointer: p.pointer(),
                    kind: p.expected_kind(),
                });
            }
        }
        for &(ptr, kind) in extra {
            if !specs.iter().any(|s| s.pointer == ptr) {
                specs.push(ColSpec { pointer: ptr, kind });
            }
        }
        let needs_crack = !specs.is_empty()
            && !self.store.catalog.stripes.is_empty()
            && specs.iter().any(|s| {
                !self.store.catalog.stripes[0]
                    .columns
                    .iter()
                    .any(|c| c.pointer == s.pointer)
            });
        if needs_crack {
            let plan = ProjectionPlan::compile(&specs).map_err(err_in)?;
            self.store.crack_columns(&plan)?;
        }
        run(VenturiQuery {
            store: self.store,
            predicates: self.predicates,
            ablate_zonemap: self.ablate_zonemap,
        })
    }
    pub fn count(self) -> Result<(usize, VenturiQueryStats), StoreError> {
        self.crack_and_run(&[], |q| q.count())
    }
    pub fn top_k_u64(
        self,
        p: &str,
        k: usize,
        descending: bool,
    ) -> Result<(Vec<u64>, VenturiQueryStats), StoreError> {
        self.crack_and_run(&[(p, ColKind::U64)], |q| q.top_k_u64(p, k, descending))
    }
    pub fn top_k_i64(
        self,
        p: &str,
        k: usize,
        descending: bool,
    ) -> Result<(Vec<i64>, VenturiQueryStats), StoreError> {
        self.crack_and_run(&[(p, ColKind::I64)], |q| q.top_k_i64(p, k, descending))
    }
    pub fn top_k_f64(
        self,
        p: &str,
        k: usize,
        descending: bool,
    ) -> Result<(Vec<f64>, VenturiQueryStats), StoreError> {
        self.crack_and_run(&[(p, ColKind::F64)], |q| q.top_k_f64(p, k, descending))
    }
    pub fn group_sum_i64(
        self,
        g: &str,
        v: &str,
    ) -> Result<(Vec<GroupSumEntry>, VenturiQueryStats), StoreError> {
        self.crack_and_run(&[(g, ColKind::DictStr), (v, ColKind::I64)], |q| {
            q.group_sum_i64(g, v)
        })
    }
}

macro_rules! def_lazy_query_ptr_ops {
    ($($fn_name:ident ($arg:ident, $kind:ident) -> $ret:ty),* $(,)?) => {
        impl<'a> LazyVenturiQuery<'a> {$(
            pub fn $fn_name(self, $arg: &str) -> Result<($ret, VenturiQueryStats), StoreError> {
                self.crack_and_run(&[($arg, ColKind::$kind)], |q| q.$fn_name($arg))
            }
        )*}
    };
}
def_lazy_query_ptr_ops!(
    collect_u64(pointer, U64) -> Vec<u64>, collect_i64(pointer, I64) -> Vec<i64>, collect_f64(pointer, F64) -> Vec<f64>, collect_str(pointer, RawStr) -> Vec<String>,
    sum_i64(pointer, I64) -> i64, sum_u64(pointer, U64) -> u64, sum_f64(pointer, F64) -> f64,
    min_max_i64(pointer, I64) -> Option<(i64, i64)>, min_max_u64(pointer, U64) -> Option<(u64, u64)>, min_max_f64(pointer, F64) -> Option<(f64, f64)>,
    group_count(dict_pointer, DictStr) -> Vec<(String, usize)>,
);
