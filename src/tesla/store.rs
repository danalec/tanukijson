// SPDX-License-Identifier: AGPL-3.0-only

//! Sequential & parallel NDJSON scanners and Tesla Pack store (`InMemory`, `DiskFile`, `Mmap`).
use super::mask::JsonMask;
use super::ngram::{JsonSig512, build_sig512_with_flags};
use super::pack::{
    DEFAULT_PACK_SIZE, DocMeta, Manifest, PackHeader, PackPlan, PackRecord, UNIT_BYTES, crc32_ieee,
    merge_buckets, prune_by_ngram_any_soa, prune_by_ngram_conj_soa, prune_by_ngram_fuzzy_soa,
    prune_by_ngram_quorum_soa,
};
use super::prefilter::{NibblePrefilter, is_pure_ascii_simd, memchr_newline, memrchr_newline};
use crate::index_parser::ParserScratch;
use crate::mmap::{BoundedFilePool, read_exact_at};
#[cfg(any(unix, windows))]
use crate::mmap::{MmapAdvice, MmapBuf};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fmt;
use std::fs::{self, File};
use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::vec::Vec;

/// Error returned when creating, opening, or querying a [`PackStore`].
#[derive(Debug)]
pub enum PackError {
    InvalidData(Cow<'static, str>),
    Io(std::io::Error),
}

impl PackError {
    #[inline]
    pub const fn new(message: &'static str) -> Self {
        Self::InvalidData(Cow::Borrowed(message))
    }
}

impl From<std::io::Error> for PackError {
    #[inline]
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

impl fmt::Display for PackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidData(msg) => f.write_str(msg),
            Self::Io(err) => err.fmt(f),
        }
    }
}

impl std::error::Error for PackError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidData(_) => None,
            Self::Io(err) => Some(err),
        }
    }
}

/// Byte-range slice boundary for bounded NDJSON chunking.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NdjsonUnit {
    pub claim_idx: usize,
    pub start: usize,
    pub end: usize,
}

#[inline]
fn split_after_newline(bytes: &[u8], start: usize, step: usize) -> usize {
    let end = (start + step).min(bytes.len());
    if end < bytes.len() {
        memchr_newline(&bytes[end..]).map_or(bytes.len(), |nl| end + nl + 1)
    } else {
        end
    }
}

/// Partition `bytes` along newline boundaries into ~`unit_bytes` [`NdjsonUnit`] slices sorted longest-first.
pub fn cut_ndjson_units(bytes: &[u8], unit_bytes: usize) -> Vec<NdjsonUnit> {
    let (target, mut units, mut start, mut claim_idx) =
        (unit_bytes.max(1024), Vec::new(), 0usize, 0usize);
    while start < bytes.len() {
        let end = split_after_newline(bytes, start, target);
        units.push(NdjsonUnit {
            claim_idx,
            start,
            end,
        });
        claim_idx += 1;
        start = end;
    }
    units.sort_by_key(|u| core::cmp::Reverse(u.end - u.start));
    units
}

use crate::byte_scan::{is_safe_archive_filename, trim_ndjson_line};

#[inline]
fn next_line<'a>(buf: &mut &'a [u8]) -> Option<&'a [u8]> {
    while !buf.is_empty() {
        let len = memchr_newline(buf).unwrap_or(buf.len());
        let line = buf[..len].strip_suffix(b"\r").unwrap_or(&buf[..len]);
        *buf = &buf[len + usize::from(len < buf.len())..];
        if !line.is_empty() {
            return Some(line);
        }
    }
    None
}

#[inline(always)]
fn for_each_trimmed_line(mut rem: &[u8], mut f: impl FnMut(&str)) {
    while let Some(raw) = next_line(&mut rem) {
        let line = trim_ndjson_line(raw);
        if !line.is_empty() {
            f(unsafe { core::str::from_utf8_unchecked(line) });
        }
    }
}

/// Parse all NDJSON documents in `input` sequentially using batched Stage-1 scanning
/// and one reused [`crate::Tape`], returning `Some(T)` matches in document order.
pub fn scan_ndjson_tape<T, F: FnMut(&crate::Tape<'_>) -> Option<T>>(
    input: &str,
    mut per_doc: F,
) -> Result<Vec<T>, crate::JsonParseError> {
    if input.is_empty() {
        return Ok(Vec::new());
    }
    let mut sc = ParserScratch::for_tokens(16 * 1024);
    let mut tape = crate::Tape::with_capacity(64, 256);
    let mut out = Vec::new();
    let bytes = input.as_bytes();
    let mut start = 0usize;
    while start < bytes.len() {
        let end = split_after_newline(bytes, start, UNIT_BYTES as usize);
        let slice = unsafe { core::str::from_utf8_unchecked(&bytes[start..end]) };
        crate::tape::for_each_ndjson_tape_batch(slice, &mut sc, &mut tape, |tp| {
            if let Some(v) = per_doc(tp) {
                out.push(v);
            }
        })?;
        start = end;
    }
    Ok(out)
}

/// Stream all NDJSON documents in `input` sequentially using batched Stage-1 [`crate::SlimBitmasks`]
/// and [`crate::LazyOndemand`], returning `Some(T)` matches in document order.
pub fn scan_ndjson_lazy<
    T,
    F: FnMut(crate::LazyValue<'_, '_>) -> Result<Option<T>, crate::JsonParseError>,
>(
    input: &str,
    mut per_doc: F,
) -> Result<Vec<T>, crate::JsonParseError> {
    if input.is_empty() {
        return Ok(Vec::new());
    }
    let mut sc = ParserScratch::for_slim(16 * 1024);
    let mut out = Vec::new();
    let bytes = input.as_bytes();
    let mut start = 0usize;
    while start < bytes.len() {
        let end = split_after_newline(bytes, start, UNIT_BYTES as usize);
        let slice = unsafe { core::str::from_utf8_unchecked(&bytes[start..end]) };
        crate::ondemand::for_each_ndjson_lazy_batch(slice, &mut sc, |doc| {
            if let Some(v) = per_doc(doc)? {
                out.push(v);
            }
            Ok(true)
        })?;
        start = end;
    }
    Ok(out)
}

/// Filter NDJSON lines in `input` using an optional [`NibblePrefilter`].
pub fn scan_ndjson_slice<T, F: FnMut(&str, &mut ParserScratch) -> Option<T>>(
    input: &str,
    prefilter: Option<&NibblePrefilter>,
    mut per_doc: F,
) -> Vec<T> {
    if input.is_empty() {
        return Vec::new();
    }
    let rem = input.as_bytes();
    let mut out = Vec::new();
    crate::pool::with_tls_scratch(|sc| {
        if let Some(pf) = prefilter
            && let nl = pf.needle()
            && !nl.contains(&b'\n')
            && !nl.contains(&b'\r')
        {
            let mut pos = 0usize;
            while pos < rem.len()
                && let Some(rel) = pf.find_first(&rem[pos..])
            {
                let hit = pos + rel;
                let raw_start = memrchr_newline(&rem[pos..hit]).map_or(pos, |r| pos + r + 1);
                let line_end = hit + memchr_newline(&rem[hit..]).unwrap_or(rem.len() - hit);
                let line = trim_ndjson_line(&rem[raw_start..line_end]);
                let ts = line.as_ptr() as usize - rem.as_ptr() as usize;
                if !line.is_empty()
                    && ((hit >= ts && hit + nl.len() <= ts + line.len()) || pf.matches(line))
                    && let Some(v) = per_doc(unsafe { core::str::from_utf8_unchecked(line) }, sc)
                {
                    out.push(v);
                }
                pos = line_end.saturating_add(1).min(rem.len());
            }
            return;
        }
        for_each_trimmed_line(rem, |line| {
            if prefilter.is_none_or(|pf| pf.matches(line.as_bytes()))
                && let Some(v) = per_doc(line, sc)
            {
                out.push(v);
            }
        });
    });
    out
}

/// Filter NDJSON lines in `input` with a [`JsonMask`], invoking `per_doc(line, branch_idx, scratch)`.
pub fn scan_ndjson_mask_slice<T, F: FnMut(&str, usize, &mut ParserScratch) -> Option<T>>(
    input: &str,
    mask: &JsonMask,
    mut per_doc: F,
) -> Vec<T> {
    if input.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    crate::pool::with_tls_scratch(|sc| {
        mask.for_each_matching_line(input.as_bytes(), |line, hit| {
            if let Some(v) = per_doc(unsafe { core::str::from_utf8_unchecked(line) }, hit, sc) {
                out.push(v);
            }
        });
    });
    out
}

/// Count NDJSON lines in `input` decided positive by `mask`.
pub fn scan_ndjson_mask_count(input: &str, mask: &JsonMask) -> usize {
    if input.is_empty() {
        return 0;
    }
    mask.count_decided_lines(input.as_bytes())
}

fn par_units_map<T: Send, S: Default + Send>(
    bytes: &[u8],
    f: impl Fn(&str, &mut S) -> Result<Vec<T>, crate::JsonParseError> + Sync,
) -> Result<Vec<T>, crate::JsonParseError> {
    let units = cut_ndjson_units(bytes, UNIT_BYTES as usize);
    let results = crate::pool::global_pool().par_map_indexed(units.len(), 2, &|idx, st: &mut S| {
        let u = units[idx];
        let slice = unsafe { core::str::from_utf8_unchecked(&bytes[u.start..u.end]) };
        Ok::<_, crate::JsonParseError>((u.claim_idx, f(slice, st)?))
    });
    let mut buckets = Vec::with_capacity(results.len());
    for r in results {
        buckets.push(r?);
    }
    Ok(merge_buckets(buckets))
}

/// Parallel NDJSON Tape scan across newline chunks, preserving deterministic `claim_idx` order.
pub fn scan_ndjson_tape_par<T: Send, F: Fn(&crate::Tape<'_>) -> Option<T> + Sync>(
    input: &str,
    per_doc: F,
) -> Result<Vec<T>, crate::JsonParseError> {
    let bytes = input.as_bytes();
    if bytes.len() <= UNIT_BYTES as usize {
        return scan_ndjson_tape(input, per_doc);
    }
    par_units_map(
        bytes,
        |slice, st: &mut Option<(ParserScratch, crate::Tape<'static>)>| {
            let pair = st.get_or_insert_with(|| {
                (
                    ParserScratch::for_tokens(16 * 1024),
                    crate::Tape::with_capacity(64, 256),
                )
            });
            struct TapeResetGuard<'g>(
                &'g mut crate::Tape<'static>,
                core::mem::ManuallyDrop<crate::Tape<'g>>,
            );
            impl Drop for TapeResetGuard<'_> {
                fn drop(&mut self) {
                    // SAFETY: `self.1` is taken once here and immediately cleared/reset back to `'static`.
                    let t = unsafe { core::mem::ManuallyDrop::take(&mut self.1) };
                    *self.0 = t.reset();
                }
            }
            let raw_tape = core::mem::take(&mut pair.1);
            // SAFETY: empty `raw_tape` has `'static` lifetime; `TapeResetGuard::drop` clears any
            // borrowed `&'slice str` and resets it back to `'static` even on error or panic.
            let erased: crate::Tape<'_> =
                unsafe { core::mem::transmute::<crate::Tape<'static>, crate::Tape<'_>>(raw_tape) };
            let mut guard = TapeResetGuard(&mut pair.1, core::mem::ManuallyDrop::new(erased));
            let mut local = Vec::new();
            crate::tape::for_each_ndjson_tape_batch(slice, &mut pair.0, &mut guard.1, |tp| {
                if let Some(v) = per_doc(tp) {
                    local.push(v);
                }
            })?;
            Ok(local)
        },
    )
}

/// Parallel NDJSON Lazy scan across newline chunks, preserving deterministic `claim_idx` order.
pub fn scan_ndjson_lazy_par<
    T: Send,
    F: Fn(crate::LazyValue<'_, '_>) -> Result<Option<T>, crate::JsonParseError> + Sync,
>(
    input: &str,
    per_doc: F,
) -> Result<Vec<T>, crate::JsonParseError> {
    let bytes = input.as_bytes();
    if bytes.len() <= UNIT_BYTES as usize {
        return scan_ndjson_lazy(input, per_doc);
    }
    par_units_map(bytes, |slice, st: &mut Option<ParserScratch>| {
        let sc = st.get_or_insert_with(|| ParserScratch::for_slim(16 * 1024));
        let mut local = Vec::new();
        crate::ondemand::for_each_ndjson_lazy_batch(slice, sc, |doc| {
            if let Some(v) = per_doc(doc)? {
                local.push(v);
            }
            Ok(true)
        })?;
        Ok(local)
    })
}

/// Parallel NDJSON slice scan with optional [`NibblePrefilter`], merging by `claim_idx`.
pub fn scan_ndjson_slice_par<T: Send, F: Fn(&str, &mut ParserScratch) -> Option<T> + Sync>(
    input: &str,
    prefilter: Option<&NibblePrefilter>,
    per_doc: F,
) -> Vec<T> {
    let bytes = input.as_bytes();
    if bytes.len() <= UNIT_BYTES as usize {
        return scan_ndjson_slice(input, prefilter, per_doc);
    }
    par_units_map(bytes, |slice, _: &mut ()| {
        Ok(scan_ndjson_slice(slice, prefilter, &per_doc))
    })
    .unwrap()
}

/// Parallel NDJSON [`JsonMask`] line scan, preserving document order via `claim_idx`.
pub fn scan_ndjson_mask_slice_par<
    T: Send,
    F: Fn(&str, usize, &mut ParserScratch) -> Option<T> + Sync,
>(
    input: &str,
    mask: &JsonMask,
    per_doc: F,
) -> Vec<T> {
    let bytes = input.as_bytes();
    if bytes.len() <= UNIT_BYTES as usize {
        return scan_ndjson_mask_slice(input, mask, per_doc);
    }
    par_units_map(bytes, |slice, _: &mut ()| {
        Ok(scan_ndjson_mask_slice(slice, mask, &per_doc))
    })
    .unwrap()
}

/// Parallel count of NDJSON lines decided positive by `mask`.
pub fn scan_ndjson_mask_count_par(input: &str, mask: &JsonMask) -> usize {
    if input.is_empty() {
        return 0;
    }
    mask.par_count_decided_lines(input.as_bytes(), UNIT_BYTES as usize)
}

const BUILD_BATCH_BLOCKS: usize = 512;
const BUILD_BATCH_BYTES: usize = 32 * 1024 * 1024;

fn prepare_doc_meta(bytes: &[u8], base_flags: u32, single: bool) -> (u32, JsonSig512) {
    let (sig, pure_ascii, no_escapes) = build_sig512_with_flags(bytes);
    let mut flags = base_flags
        | if single && bytes.is_empty() {
            DocMeta::FLAG_EMPTY
        } else {
            0
        }
        | if pure_ascii {
            DocMeta::FLAG_PURE_ASCII
        } else {
            0
        }
        | if no_escapes {
            DocMeta::FLAG_NO_ESCAPES
        } else {
            0
        };
    if single
        && bytes
            .iter()
            .find(|&&b| !matches!(b, b' ' | b'\t' | b'\n' | b'\r'))
            == Some(&b'{')
    {
        flags |= DocMeta::FLAG_IS_OBJECT;
    }
    (flags, sig)
}

/// Builder producing an in-memory or disk-backed indexed [`PackStore`].
#[derive(Debug)]
pub struct PackBuilder {
    target_pack_size: u64,
    pack_id: u32,
    next_doc_id: u64,
    payload: Vec<u8>,
    pack_docs: u32,
    packs: Vec<Vec<u8>>,
    manifest: Manifest,
    dir: Option<PathBuf>,
    pending_err: Option<PackError>,
}

impl Default for PackBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl PackBuilder {
    /// Create a new empty in-memory [`PackBuilder`] with default pack size (`16 MiB`).
    pub fn new() -> Self {
        Self {
            target_pack_size: DEFAULT_PACK_SIZE,
            pack_id: 0,
            next_doc_id: 0,
            payload: Vec::new(),
            pack_docs: 0,
            packs: Vec::new(),
            manifest: Manifest::default(),
            dir: None,
            pending_err: None,
        }
    }

    /// Create a directory-backed [`PackBuilder`] that streams `.tvj` packs to `dir`.
    pub fn create(dir: impl AsRef<Path>) -> Result<Self, PackError> {
        let path = dir.as_ref().to_path_buf();
        fs::create_dir_all(&path)?;
        let mut b = Self::new();
        b.dir = Some(path);
        Ok(b)
    }

    pub fn set_target_pack_size(&mut self, bytes: u64) {
        self.target_pack_size = bytes.max(4096);
    }

    fn commit_prepared(&mut self, bytes: &[u8], flags: u32, sig: JsonSig512) {
        let content_len = self.payload.len().saturating_sub(PackHeader::SIZE) as u64;
        if content_len > 0 && content_len.saturating_add(bytes.len() as u64) > self.target_pack_size
        {
            self.flush_pack();
        }
        if self.payload.len() < PackHeader::SIZE {
            self.payload.resize(PackHeader::SIZE, 0);
        }
        let offset = (self.payload.len() - PackHeader::SIZE) as u64;
        self.payload.extend_from_slice(bytes);
        self.manifest.docs_meta.push(DocMeta {
            doc_id: self.next_doc_id,
            pack_id: self.pack_id,
            flags_and_pad: flags,
            offset,
            length: bytes.len() as u64,
        });
        self.manifest.ngrams.push(sig);
        self.next_doc_id += 1;
        self.pack_docs += 1;
    }

    pub fn add_document(&mut self, doc: &[u8]) {
        let (flags, sig) = prepare_doc_meta(doc, 0, true);
        self.commit_prepared(doc, flags, sig);
    }

    fn ingest_slices<'a>(
        &mut self,
        base_flags: u32,
        single: bool,
        iter: impl Iterator<Item = &'a [u8]>,
    ) {
        for slice in iter {
            let (flags, sig) = prepare_doc_meta(slice, base_flags, single);
            self.commit_prepared(slice, flags, sig);
        }
    }

    fn flush_clustered(
        &mut self,
        buf: &mut Vec<u8>,
        ranges: &mut Vec<(usize, usize)>,
        force: bool,
    ) {
        if !ranges.is_empty()
            && (force || ranges.len() >= BUILD_BATCH_BLOCKS || buf.len() >= BUILD_BATCH_BYTES)
        {
            if ranges.len() >= 2 && crate::pool::effective_threads() > 1 {
                let r_ref = ranges.as_slice();
                let b_ref = buf.as_slice();
                let prepared =
                    crate::pool::global_pool().par_map_indexed(r_ref.len(), 4, &|i, _: &mut ()| {
                        let (s, e) = r_ref[i];
                        prepare_doc_meta(&b_ref[s..e], DocMeta::FLAG_NDJSON_BLOCK, false)
                    });
                for (&(s, e), (flags, sig)) in r_ref.iter().zip(prepared) {
                    self.commit_prepared(&b_ref[s..e], flags, sig);
                }
            } else {
                for &(s, e) in ranges.iter() {
                    let slice = &buf[s..e];
                    let (flags, sig) = prepare_doc_meta(slice, DocMeta::FLAG_NDJSON_BLOCK, false);
                    self.commit_prepared(slice, flags, sig);
                }
            }
            buf.clear();
            ranges.clear();
        }
    }

    pub fn add_ndjson_clustered<K: Ord, F: Fn(&[u8]) -> K>(
        &mut self,
        ndjson: &[u8],
        target_block_bytes: usize,
        route_key: F,
    ) {
        let (target, mut rem) = (target_block_bytes.max(4096), ndjson);
        let base_ptr = ndjson.as_ptr() as usize;
        let est_lines = (ndjson.len() / 96).max(64);
        // Flat bucket arena: avoids per-key Vec<&[u8]> allocations
        // and halves per-line metadata from 16B fat slices to 8B (offset_u32, len_u32) spans.
        let mut spans: Vec<(usize, usize)> = Vec::with_capacity(est_lines);
        let mut arena = crate::bpath_prim::SwarBucketArena::with_buckets(16, est_lines);
        let mut cache: Vec<(K, usize)> = Vec::with_capacity(16);
        let mut overflow: Option<BTreeMap<K, usize>> = None;
        let mut next_bucket = 0usize;
        while let Some(line) = next_line(&mut rem) {
            let line_idx = spans.len() as u32;
            let off = (line.as_ptr() as usize) - base_ptr;
            crate::bpath_prim::fast_push(&mut spans, (off, line.len()));
            let key = route_key(line);
            let b = if let Some(map) = &mut overflow {
                *map.entry(key).or_insert_with(|| {
                    let id = next_bucket;
                    next_bucket += 1;
                    id
                })
            } else if let Some(pos) = cache.iter().position(|(k, _)| *k == key) {
                let id = cache[pos].1;
                if pos != 0 {
                    cache.swap(0, pos);
                }
                id
            } else if cache.len() < 16 {
                let id = next_bucket;
                next_bucket += 1;
                cache.push((key, id));
                id
            } else {
                let mut map: BTreeMap<K, usize> = cache.drain(..).collect();
                let id = *map.entry(key).or_insert_with(|| {
                    let id = next_bucket;
                    next_bucket += 1;
                    id
                });
                overflow = Some(map);
                id
            };
            arena.push_fifo(b, line_idx);
        }
        let ordered: Vec<usize> = overflow.map_or_else(
            || {
                cache.sort_by(|a, b| a.0.cmp(&b.0));
                cache.into_iter().map(|(_, b)| b).collect()
            },
            |m| m.into_values().collect(),
        );
        self.commit_clustered_spans(ndjson, &spans, &arena, &ordered, target);
    }

    pub(crate) fn commit_clustered_spans(
        &mut self,
        ndjson: &[u8],
        spans: &[(usize, usize)],
        arena: &crate::bpath_prim::SwarBucketArena,
        ordered: &[usize],
        target_block_bytes: usize,
    ) {
        let target = target_block_bytes.max(4096);
        let cap = BUILD_BATCH_BLOCKS
            .saturating_mul(target)
            .min(BUILD_BATCH_BYTES)
            .max(target + 4096);
        let (mut buf, mut ranges) = (
            Vec::with_capacity(cap),
            Vec::with_capacity(BUILD_BATCH_BLOCKS),
        );
        for &b in ordered {
            let mut bstart = buf.len();
            for line_idx in arena.iter_bucket(b) {
                let (off, len) = unsafe { *spans.get_unchecked(line_idx as usize) };
                let line = unsafe { ndjson.get_unchecked(off..off + len) };
                if buf.len() > bstart && (buf.len() - bstart) + len + 1 > target {
                    ranges.push((bstart, buf.len()));
                    self.flush_clustered(&mut buf, &mut ranges, false);
                    bstart = buf.len();
                }
                crate::bpath_prim::fast_extend_bytes(&mut buf, line);
                crate::bpath_prim::fast_push(&mut buf, b'\n');
            }
            if buf.len() > bstart {
                ranges.push((bstart, buf.len()));
                self.flush_clustered(&mut buf, &mut ranges, false);
            }
        }
        self.flush_clustered(&mut buf, &mut ranges, true);
    }

    pub fn add_ndjson_blocks(&mut self, ndjson: &[u8], target_block_bytes: usize) {
        let (target, mut pos) = (target_block_bytes.max(4096), 0usize);
        let mut ranges = Vec::with_capacity((ndjson.len() / target) + 2);
        while pos < ndjson.len() {
            let end = split_after_newline(ndjson, pos, target);
            if end > pos {
                ranges.push((pos, end));
            }
            pos = end;
        }
        if ranges.len() >= 2 && crate::pool::effective_threads() > 1 {
            let r_ref = ranges.as_slice();
            let prepared =
                crate::pool::global_pool().par_map_indexed(r_ref.len(), 4, &|i, _: &mut ()| {
                    let (s, e) = r_ref[i];
                    prepare_doc_meta(&ndjson[s..e], DocMeta::FLAG_NDJSON_BLOCK, false)
                });
            for (&(s, e), (flags, sig)) in r_ref.iter().zip(prepared) {
                self.commit_prepared(&ndjson[s..e], flags, sig);
            }
        } else {
            for (s, e) in ranges {
                let slice = &ndjson[s..e];
                let (flags, sig) = prepare_doc_meta(slice, DocMeta::FLAG_NDJSON_BLOCK, false);
                self.commit_prepared(slice, flags, sig);
            }
        }
    }

    pub fn add_ndjson(&mut self, mut ndjson: &[u8]) {
        let n_threads = crate::pool::effective_threads();
        if ndjson.len() >= 256 * 1024 && n_threads > 1 {
            let step = (ndjson.len() / (n_threads * 4).max(2)).max(65_536);
            let mut chunks = Vec::new();
            let mut off = 0usize;
            while off < ndjson.len() {
                let end = split_after_newline(ndjson, off, step);
                if end > off {
                    chunks.push((off, end));
                }
                off = end;
            }
            if chunks.len() >= 2 {
                let c_ref = chunks.as_slice();
                let prepared = crate::pool::global_pool().par_map_indexed(
                    c_ref.len(),
                    1,
                    &|ci, _: &mut ()| {
                        let (s, e) = c_ref[ci];
                        let base_ptr = ndjson.as_ptr() as usize;
                        let mut rem = &ndjson[s..e];
                        let mut lines = Vec::new();
                        while let Some(line) = next_line(&mut rem) {
                            let start = (line.as_ptr() as usize) - base_ptr;
                            let (flags, sig) = prepare_doc_meta(line, 0, true);
                            lines.push((start, start + line.len(), flags, sig));
                        }
                        lines
                    },
                );
                for batch in prepared {
                    for (start, end, flags, sig) in batch {
                        self.commit_prepared(&ndjson[start..end], flags, sig);
                    }
                }
                return;
            }
        }
        self.ingest_slices(0, true, core::iter::from_fn(|| next_line(&mut ndjson)));
    }

    fn flush_pack(&mut self) {
        if self.payload.len() <= PackHeader::SIZE && self.pack_docs == 0 {
            return;
        }
        if self.payload.len() < PackHeader::SIZE {
            self.payload.resize(PackHeader::SIZE, 0);
        }
        let content = &self.payload[PackHeader::SIZE..];
        let (filename, crc, clen) = (
            format!("pack_{:05}.tvj", self.pack_id),
            crc32_ieee(content),
            content.len() as u64,
        );
        PackHeader {
            pack_id: self.pack_id,
            doc_count: self.pack_docs,
            content_len: clen,
            content_crc32: crc,
        }
        .write_to(&mut self.payload[..PackHeader::SIZE]);
        if let Some(ref dir) = self.dir {
            if self.pending_err.is_none()
                && let Err(e) = fs::write(dir.join(&filename), &self.payload)
            {
                self.pending_err = Some(PackError::Io(e));
            }
            self.payload.truncate(PackHeader::SIZE);
            self.payload[..PackHeader::SIZE].fill(0);
        } else {
            self.packs.push(core::mem::take(&mut self.payload));
        }
        self.manifest.packs.push(PackRecord {
            pack_id: self.pack_id,
            filename,
            doc_count: self.pack_docs,
            content_len: clen,
            content_crc32: crc,
        });
        self.pack_id += 1;
        self.pack_docs = 0;
    }

    /// Finalize into an in-memory [`PackStore`].
    pub fn finish(mut self) -> PackStore {
        self.flush_pack();
        PackStore {
            manifest: self.manifest,
            backend: Arc::new(PackBackend::InMemory(self.packs)),
            verify_crc_on_query: false,
        }
    }

    /// Finalize a [`PackBuilder::create`] directory store, flushing `manifest.tvm` and
    /// returning a [`DiskFile`](PackStore::open)-backed [`PackStore`].
    pub fn finish_dir(mut self) -> Result<PackStore, PackError> {
        self.flush_pack();
        if let Some(err) = self.pending_err.take() {
            return Err(err);
        }
        let dir = self
            .dir
            .ok_or_else(|| PackError::new("finish_dir requires PackBuilder::create"))?;
        fs::write(dir.join("manifest.tvm"), self.manifest.encode())?;
        let filenames = self
            .manifest
            .packs
            .iter()
            .map(|p| p.filename.clone())
            .collect();
        Ok(PackStore {
            manifest: self.manifest,
            backend: Arc::new(PackBackend::DiskFile {
                dir,
                filenames,
                pool: BoundedFilePool::default(),
            }),
            verify_crc_on_query: false,
        })
    }
}

/// Statistics produced by [`PackStore`] query methods.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PackQueryStats {
    pub total_docs: usize,
    pub pruned_docs: usize,
    pub surviving_docs: usize,
    pub total_pack_bytes: u64,
    pub bytes_read: u64,
    pub units_issued: usize,
}

#[inline]
fn decode_doc_str<'a>(slice: &'a [u8], loc: &DocMeta, unit_ascii: bool) -> Option<&'a str> {
    if unit_ascii || (loc.is_pure_ascii() && is_pure_ascii_simd(slice)) {
        Some(unsafe { core::str::from_utf8_unchecked(slice) })
    } else {
        core::str::from_utf8(slice).ok()
    }
}

fn load_manifest(dir: &Path) -> Result<Manifest, PackError> {
    let mbytes = fs::read(dir.join("manifest.tvm"))?;
    Manifest::decode(&mbytes).map_err(PackError::new)
}

fn validate_pack_filename(name: &str) -> Result<(), PackError> {
    if is_safe_archive_filename(name) {
        Ok(())
    } else {
        Err(PackError::new("invalid pack filename"))
    }
}

fn try_u(v: u64, msg: &'static str) -> Result<usize, PackError> {
    usize::try_from(v).map_err(|_| PackError::new(msg))
}

fn validate_pack_bytes(rec: &PackRecord, blob: &[u8]) -> Result<(), PackError> {
    validate_pack_filename(&rec.filename)?;
    let hdr = PackHeader::decode(blob).map_err(PackError::new)?;
    if hdr.pack_id != rec.pack_id || hdr.content_len != rec.content_len {
        return Err(PackError::new("pack header mismatch"));
    }
    let expected_len = (PackHeader::SIZE as u64)
        .checked_add(rec.content_len)
        .ok_or_else(|| PackError::new("pack length overflow"))?;
    if blob.len() as u64 != expected_len {
        return Err(PackError::new("pack length mismatch"));
    }
    let payload = &blob[PackHeader::SIZE..];
    if crc32_ieee(payload) != hdr.content_crc32 || hdr.content_crc32 != rec.content_crc32 {
        return Err(PackError::new("pack crc32 mismatch"));
    }
    Ok(())
}

#[derive(Debug)]
enum PackBackend {
    InMemory(Vec<Vec<u8>>),
    DiskFile {
        dir: PathBuf,
        filenames: Vec<String>,
        pool: BoundedFilePool,
    },
    #[cfg(any(unix, windows))]
    Mmap {
        maps: Vec<MmapBuf>,
    },
}

/// Indexed Tesla Valve pack store backed by in-memory blobs, lazy disk files, or OS `mmap`.
#[derive(Clone, Debug)]
pub struct PackStore {
    manifest: Manifest,
    backend: Arc<PackBackend>,
    verify_crc_on_query: bool,
}

impl Default for PackStore {
    fn default() -> Self {
        Self {
            manifest: Manifest::default(),
            backend: Arc::new(PackBackend::InMemory(Vec::new())),
            verify_crc_on_query: false,
        }
    }
}

impl PackStore {
    /// Access the decoded [`Manifest`].
    #[inline]
    pub fn manifest(&self) -> &Manifest {
        &self.manifest
    }

    /// Access in-memory serialized `.tvj` pack blobs, or `None` for disk/mmap stores.
    #[inline]
    pub fn packs_in_memory(&self) -> Option<&[Vec<u8>]> {
        match self.backend.as_ref() {
            PackBackend::InMemory(p) => Some(p),
            _ => None,
        }
    }

    /// Configure whether subsequent queries re-verify whole-pack CRC32 checksums (default `false`).
    #[inline]
    pub fn with_verify_crc(mut self, verify: bool) -> Self {
        self.verify_crc_on_query = verify;
        self
    }

    /// Encode the store's [`Manifest`] into the `.tvm` binary format.
    pub fn encode_manifest(&self) -> Vec<u8> {
        self.manifest.encode()
    }

    /// Reconstruct an in-memory [`PackStore`] from encoded `manifest.tvm` bytes and raw `.tvj` pack blobs,
    /// validating pack filenames, headers, lengths, and CRC32 checksums.
    pub fn from_parts(manifest_bytes: &[u8], packs: Vec<Vec<u8>>) -> Result<Self, PackError> {
        let manifest = Manifest::decode(manifest_bytes).map_err(PackError::new)?;
        if packs.len() != manifest.packs.len() {
            return Err(PackError::new("pack count does not match manifest"));
        }
        for (rec, blob) in manifest.packs.iter().zip(&packs) {
            validate_pack_bytes(rec, blob)?;
        }
        Ok(Self {
            manifest,
            backend: Arc::new(PackBackend::InMemory(packs)),
            verify_crc_on_query: false,
        })
    }

    /// Open a disk-backed [`PackStore`] from `dir`, verifying `manifest.tvm` and pack CRC32s on open.
    pub fn open(dir: impl AsRef<Path>) -> Result<Self, PackError> {
        let dir = dir.as_ref().to_path_buf();
        let manifest = load_manifest(&dir)?;
        let mut filenames = Vec::with_capacity(manifest.packs.len());
        let mut scratch = Vec::new();
        for rec in &manifest.packs {
            validate_pack_filename(&rec.filename)?;
            let mut file = File::open(dir.join(&rec.filename))?;
            let meta_len = file.metadata()?.len();
            let expected_len = (PackHeader::SIZE as u64)
                .checked_add(rec.content_len)
                .ok_or_else(|| PackError::new("pack length overflow"))?;
            if meta_len != expected_len {
                return Err(PackError::new("pack length mismatch"));
            }
            let expected_usize = try_u(expected_len, "pack exceeds address space")?;
            scratch.resize(expected_usize, 0);
            file.read_exact(&mut scratch)?;
            validate_pack_bytes(rec, &scratch)?;
            filenames.push(rec.filename.clone());
        }
        Ok(Self {
            manifest,
            backend: Arc::new(PackBackend::DiskFile {
                dir,
                filenames,
                pool: BoundedFilePool::default(),
            }),
            verify_crc_on_query: false,
        })
    }

    /// Open a read-only `mmap`-backed [`PackStore`] from `dir`, verifying `manifest.tvm` and pack CRC32s.
    ///
    /// # Safety
    /// Caller must ensure underlying `.tvj` files in `dir` are immutable and never truncated
    /// while the returned [`PackStore`] (or any clone) is alive.
    #[cfg(any(unix, windows))]
    pub unsafe fn open_mmap(dir: impl AsRef<Path>) -> Result<Self, PackError> {
        let dir = dir.as_ref();
        let manifest = load_manifest(dir)?;
        let mut maps = Vec::with_capacity(manifest.packs.len());
        for rec in &manifest.packs {
            validate_pack_filename(&rec.filename)?;
            // SAFETY: upheld by caller's immutability guarantee for `open_mmap`.
            let map = unsafe { MmapBuf::open(&dir.join(&rec.filename), MmapAdvice::Random)? };
            validate_pack_bytes(rec, &map)?;
            maps.push(map);
        }
        Ok(Self {
            manifest,
            backend: Arc::new(PackBackend::Mmap { maps }),
            verify_crc_on_query: false,
        })
    }

    fn verify_referenced_packs(&self, units: &[super::pack::Unit]) -> Result<(), PackError> {
        let n_packs = self.manifest.packs.len();
        let mut checked_bits: u64 = 0;
        let mut checked_vec = if n_packs > 64 {
            std::vec![false; n_packs]
        } else {
            Vec::new()
        };
        let mut scratch = Vec::new();
        for u in units {
            let p_idx = u.pack as usize;
            if p_idx >= n_packs {
                return Err(PackError::new("invalid pack index in plan"));
            }
            if n_packs <= 64 {
                let bit = 1u64 << p_idx;
                if (checked_bits & bit) != 0 {
                    continue;
                }
                checked_bits |= bit;
            } else {
                if checked_vec[p_idx] {
                    continue;
                }
                checked_vec[p_idx] = true;
            }
            let rec = &self.manifest.packs[p_idx];
            match self.backend.as_ref() {
                PackBackend::InMemory(packs) => {
                    let blob = packs
                        .get(p_idx)
                        .ok_or_else(|| PackError::new("missing pack blob"))?;
                    validate_pack_bytes(rec, blob)?;
                }
                #[cfg(any(unix, windows))]
                PackBackend::Mmap { maps } => {
                    let map = maps
                        .get(p_idx)
                        .ok_or_else(|| PackError::new("missing pack mmap"))?;
                    validate_pack_bytes(rec, map)?;
                }
                PackBackend::DiskFile {
                    dir,
                    filenames,
                    pool,
                } => {
                    let fname = filenames
                        .get(p_idx)
                        .ok_or_else(|| PackError::new("missing pack file"))?;
                    let file = pool.get_or_open(&dir.join(fname))?;
                    let expected = try_u(
                        (PackHeader::SIZE as u64)
                            .checked_add(rec.content_len)
                            .ok_or_else(|| PackError::new("pack length overflow"))?,
                        "pack exceeds address space",
                    )?;
                    scratch.resize(expected, 0);
                    read_exact_at(&file, 0, &mut scratch[..expected])?;
                    validate_pack_bytes(rec, &scratch[..expected])?;
                }
            }
        }
        Ok(())
    }

    fn execute_plan<T, F: FnMut(&[u8], bool, &DocMeta, &mut Option<ParserScratch>, &mut Vec<T>)>(
        &self,
        mode: PruneMode<'_>,
        process_doc: F,
    ) -> Result<(Vec<T>, PackQueryStats), PackError> {
        #[cfg(all(
            any(target_arch = "x86_64", target_arch = "x86"),
            target_feature = "sse2"
        ))]
        if crate::detect::avx2() && crate::detect::bmi2_popcnt() {
            #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
            unsafe fn run_avx2<
                T,
                F: FnMut(&[u8], bool, &DocMeta, &mut Option<ParserScratch>, &mut Vec<T>),
            >(
                store: &PackStore,
                mode: PruneMode<'_>,
                process_doc: F,
            ) -> Result<(Vec<T>, PackQueryStats), PackError> {
                store.execute_plan_core(mode, process_doc)
            }
            return unsafe { run_avx2(self, mode, process_doc) };
        }
        self.execute_plan_core(mode, process_doc)
    }

    #[inline(always)]
    fn execute_plan_core<
        T,
        F: FnMut(&[u8], bool, &DocMeta, &mut Option<ParserScratch>, &mut Vec<T>),
    >(
        &self,
        mode: PruneMode<'_>,
        mut process_doc: F,
    ) -> Result<(Vec<T>, PackQueryStats), PackError> {
        for p in &self.manifest.packs {
            validate_pack_filename(&p.filename)?;
        }
        let n_backend_packs = match self.backend.as_ref() {
            PackBackend::InMemory(p) => p.len(),
            PackBackend::DiskFile { filenames, .. } => filenames.len(),
            #[cfg(any(unix, windows))]
            PackBackend::Mmap { maps } => maps.len(),
        };
        if n_backend_packs < self.manifest.packs.len() {
            return Err(PackError::new("missing pack blob"));
        }
        let total_pack_bytes = self
            .manifest
            .packs
            .iter()
            .fold(0u64, |a, p| a.saturating_add(p.content_len));
        let total_docs = self.manifest.docs_meta.len();
        let active: Vec<u32> = self
            .manifest
            .docs_meta
            .iter()
            .enumerate()
            .filter(|(_, d)| !d.is_deleted() && !d.is_empty())
            .map(|(i, _)| i as u32)
            .collect();
        let (mut kept, pruned_docs) = match mode {
            PruneMode::Any(qs) => prune_by_ngram_any_soa(active, &self.manifest.ngrams, qs),
            PruneMode::Conj(qs) => prune_by_ngram_conj_soa(active, &self.manifest.ngrams, qs),
            PruneMode::Quorum(qs, min_k) => {
                prune_by_ngram_quorum_soa(active, &self.manifest.ngrams, qs, min_k)
            }
            PruneMode::Fuzzy(q, max_miss) => {
                prune_by_ngram_fuzzy_soa(active, &self.manifest.ngrams, q, max_miss)
            }
            PruneMode::KleeneTape(tape, qs, c) => {
                tape.prune_doc_sigs512_kleene(active, &self.manifest.ngrams, qs, c)
            }
        };
        if kept.is_empty() {
            return Ok((
                Vec::new(),
                PackQueryStats {
                    total_docs,
                    pruned_docs,
                    total_pack_bytes,
                    ..PackQueryStats::default()
                },
            ));
        }
        // Backend-calibrated shortest-path extent coalescing threshold (alpha):
        // InMemory has zero syscall cost (alpha = 0), Mmap pays ~64B cache/page proximity,
        // DiskFile amortizes pread latency over ~8 KiB.
        let alpha_gap: u64 = match self.backend.as_ref() {
            PackBackend::InMemory(_) => 0,
            #[cfg(any(unix, windows))]
            PackBackend::Mmap { .. } => 64,
            PackBackend::DiskFile { .. } => 8 * 1024,
        };
        // Stack fast-path for small survivor sets (`kept.len() <= 16`): skip PackPlan heap allocations.
        let mut small_units = [super::pack::Unit {
            pack: 0,
            first: 0,
            last: 0,
            start: 0,
            len: 0,
        }; 16];
        let mut small_n = 0usize;
        let plan_opt = if kept.len() <= 16 {
            let mut small_files = [(0usize, 0u64, 0u32); 16];
            for (k, &di) in kept.iter().enumerate() {
                let m = &self.manifest.docs_meta[di as usize];
                let pidx = self
                    .manifest
                    .packs
                    .iter()
                    .position(|p| p.pack_id == m.pack_id)
                    .ok_or_else(|| PackError::new("invalid pack id in manifest"))?;
                small_files[k] = (pidx, m.offset, di);
            }
            small_files[..kept.len()].sort_unstable_by_key(|&(p, off, _)| (p, off));
            for k in 0..kept.len() {
                kept[k] = small_files[k].2;
            }
            let mut k = 0usize;
            while k < kept.len() {
                let p_idx = small_files[k].0;
                let first = k;
                let start = self.manifest.docs_meta[kept[k] as usize].offset;
                let mut end = start;
                while k < kept.len() && small_files[k].0 == p_idx {
                    let f = &self.manifest.docs_meta[kept[k] as usize];
                    let f_end = f.offset.saturating_add(f.length);
                    if k > first
                        && (f.offset < start
                            || f.offset.saturating_sub(end) > alpha_gap
                            || f_end.saturating_sub(start) > u64::from(UNIT_BYTES))
                    {
                        break;
                    }
                    end = end.max(f_end);
                    k += 1;
                }
                small_units[small_n] = super::pack::Unit {
                    pack: p_idx as u32,
                    first: first as u32,
                    last: k as u32,
                    start,
                    len: end.saturating_sub(start),
                };
                small_n += 1;
            }
            None
        } else {
            Some(PackPlan::build_with_gap(&self.manifest, &kept, alpha_gap))
        };
        let (plan_files, units): (&[u32], &[super::pack::Unit]) = match &plan_opt {
            Some(p) => (&p.files, &p.units),
            None => (&kept, &small_units[..small_n]),
        };
        if self.verify_crc_on_query {
            self.verify_referenced_packs(units)?;
        }
        let stats = PackQueryStats {
            total_docs,
            pruned_docs,
            surviving_docs: kept.len(),
            total_pack_bytes,
            bytes_read: units.iter().fold(0u64, |a, u| a.saturating_add(u.len)),
            units_issued: units.len(),
        };
        let mut scratch: Option<ParserScratch> = None;
        let mut io_scratch = Vec::new();
        let mut buckets: Vec<((u32, u32), Vec<T>)> = Vec::with_capacity(units.len());
        for u in units {
            let p_idx = u.pack as usize;
            let pack_rec = self
                .manifest
                .packs
                .get(p_idx)
                .ok_or_else(|| PackError::new("invalid pack index in plan"))?;
            if u.start
                .checked_add(u.len)
                .is_none_or(|e| e > pack_rec.content_len)
            {
                return Err(PackError::new("pack unit exceeds content_len"));
            }
            let unit_off = try_u(
                (PackHeader::SIZE as u64)
                    .checked_add(u.start)
                    .ok_or_else(|| PackError::new("pack unit offset overflow"))?,
                "pack unit exceeds address space",
            )?;
            let unit_len = try_u(u.len, "pack unit exceeds address space")?;
            let unit_end = unit_off
                .checked_add(unit_len)
                .ok_or_else(|| PackError::new("pack unit offset overflow"))?;
            let unit_slice: &[u8] = match self.backend.as_ref() {
                PackBackend::InMemory(packs) => packs
                    .get(p_idx)
                    .and_then(|b| b.get(unit_off..unit_end))
                    .ok_or_else(|| PackError::new("pack unit exceeds blob length"))?,
                #[cfg(any(unix, windows))]
                PackBackend::Mmap { maps } => maps
                    .get(p_idx)
                    .and_then(|b| b.get(unit_off..unit_end))
                    .ok_or_else(|| PackError::new("pack unit exceeds blob length"))?,
                PackBackend::DiskFile {
                    dir,
                    filenames,
                    pool,
                } => {
                    let fname = filenames
                        .get(p_idx)
                        .ok_or_else(|| PackError::new("missing pack file"))?;
                    let file = pool.get_or_open(&dir.join(fname))?;
                    io_scratch.resize(unit_len, 0);
                    read_exact_at(&file, unit_off as u64, &mut io_scratch[..unit_len])?;
                    &io_scratch[..unit_len]
                }
            };
            let unit_ascii = false;
            let mut local = Vec::new();
            for &di in &plan_files[u.first as usize..u.last as usize] {
                let meta = &self.manifest.docs_meta[di as usize];
                let rel = try_u(
                    meta.offset
                        .checked_sub(u.start)
                        .ok_or_else(|| PackError::new("invalid doc offset in unit"))?,
                    "doc offset overflow",
                )?;
                let dlen = try_u(meta.length, "doc length exceeds address space")?;
                let slice = rel
                    .checked_add(dlen)
                    .and_then(|e| unit_slice.get(rel..e))
                    .ok_or_else(|| PackError::new("doc extent out of bounds"))?;
                process_doc(slice, unit_ascii, meta, &mut scratch, &mut local);
            }
            buckets.push(((u.pack, u.first), local));
        }
        Ok((merge_buckets(buckets), stats))
    }

    pub fn query<T, F: FnMut(&str, &DocMeta, &mut ParserScratch) -> Option<T>>(
        &self,
        query_sig: Option<&JsonSig512>,
        prefilter: Option<&NibblePrefilter>,
        per_doc: F,
    ) -> Result<(Vec<T>, PackQueryStats), PackError> {
        self.query_any(
            query_sig.map_or(&[][..], core::slice::from_ref),
            prefilter,
            per_doc,
        )
    }

    fn query_mode<T, F: FnMut(&str, &DocMeta, &mut ParserScratch) -> Option<T>>(
        &self,
        mode: PruneMode<'_>,
        prefilter: Option<&NibblePrefilter>,
        mut per_doc: F,
    ) -> Result<(Vec<T>, PackQueryStats), PackError> {
        self.execute_plan(mode, |slice, unit_ascii, meta, scratch, out| {
            if prefilter.is_none_or(|pf| pf.matches(slice))
                && let Some(text) = decode_doc_str(slice, meta, unit_ascii)
            {
                let sc = scratch.get_or_insert_with(|| ParserScratch::for_tokens(4096));
                if let Some(v) = per_doc(text, meta, sc) {
                    out.push(v);
                }
            }
        })
    }

    pub fn query_any<T, F: FnMut(&str, &DocMeta, &mut ParserScratch) -> Option<T>>(
        &self,
        query_sigs: &[JsonSig512],
        prefilter: Option<&NibblePrefilter>,
        per_doc: F,
    ) -> Result<(Vec<T>, PackQueryStats), PackError> {
        self.query_mode(PruneMode::Any(query_sigs), prefilter, per_doc)
    }

    pub fn query_conj<T, F: FnMut(&str, &DocMeta, &mut ParserScratch) -> Option<T>>(
        &self,
        query_sigs: &[JsonSig512],
        prefilter: Option<&NibblePrefilter>,
        per_doc: F,
    ) -> Result<(Vec<T>, PackQueryStats), PackError> {
        self.query_mode(PruneMode::Conj(query_sigs), prefilter, per_doc)
    }

    /// Quorum `.tvj` query pruning documents via 64-lane vertical `CSA64` Carry-Save sieving:
    /// inspects only documents matching **at least `min_matched`** out of `query_sigs.len()`
    /// 512-bit query signatures.
    pub fn query_quorum<T, F: FnMut(&str, &DocMeta, &mut ParserScratch) -> Option<T>>(
        &self,
        query_sigs: &[JsonSig512],
        min_matched: usize,
        prefilter: Option<&NibblePrefilter>,
        per_doc: F,
    ) -> Result<(Vec<T>, PackQueryStats), PackError> {
        self.query_mode(
            PruneMode::Quorum(query_sigs, min_matched),
            prefilter,
            per_doc,
        )
    }

    /// Error-tolerant / fuzzy `.tvj` query pruning documents missing at most `max_missing_bits`
    /// out of `query_sig`'s 512-bit trigram positions.
    pub fn query_fuzzy<T, F: FnMut(&str, &DocMeta, &mut ParserScratch) -> Option<T>>(
        &self,
        query_sig: &JsonSig512,
        max_missing_bits: u32,
        prefilter: Option<&NibblePrefilter>,
        per_doc: F,
    ) -> Result<(Vec<T>, PackQueryStats), PackError> {
        self.query_mode(
            PruneMode::Fuzzy(query_sig, max_missing_bits),
            prefilter,
            per_doc,
        )
    }

    /// Soundly prune `.tvj` documents via a compiled [`crate::bitmask_tape::BitmaskPredicateTape`]
    /// using Kleene dual-rail Bloom semantics (`0` false negatives under `NOT`/`XOR`/`ITE`,
    /// short-circuiting to `0` bytes read when `constraints` prove `UNSAT`).
    pub fn query_predicate_tape<T, F: FnMut(&str, &DocMeta, &mut ParserScratch) -> Option<T>>(
        &self,
        tape: &crate::bitmask_tape::BitmaskPredicateTape,
        atom_queries: &[JsonSig512],
        constraints: Option<&crate::bitmask_tape::PredicateConstraints<'_>>,
        prefilter: Option<&NibblePrefilter>,
        per_doc: F,
    ) -> Result<(Vec<T>, PackQueryStats), PackError> {
        self.query_mode(
            PruneMode::KleeneTape(tape, atom_queries, constraints),
            prefilter,
            per_doc,
        )
    }

    pub fn block_query<T, F: FnMut(&str, usize, &DocMeta, &mut ParserScratch) -> Option<T>>(
        &self,
        query_sig: Option<&JsonSig512>,
        mask: Option<&JsonMask>,
        per_line: F,
    ) -> Result<(Vec<T>, PackQueryStats), PackError> {
        self.block_query_any(
            query_sig.map_or(&[][..], core::slice::from_ref),
            mask,
            per_line,
        )
    }

    fn block_query_mode<T, F: FnMut(&str, usize, &DocMeta, &mut ParserScratch) -> Option<T>>(
        &self,
        mode: PruneMode<'_>,
        mask: Option<&JsonMask>,
        mut per_line: F,
    ) -> Result<(Vec<T>, PackQueryStats), PackError> {
        self.execute_plan(mode, |slice, unit_ascii, meta, scratch, out| {
            if let Some(m) = mask {
                m.for_each_matching_line(slice, |line, hit| {
                    if let Some(text) = decode_doc_str(line, meta, unit_ascii) {
                        let sc = scratch.get_or_insert_with(|| ParserScratch::for_tokens(4096));
                        if let Some(v) = per_line(text, hit, meta, sc) {
                            out.push(v);
                        }
                    }
                });
            } else if let Some(block_str) = decode_doc_str(slice, meta, unit_ascii) {
                for_each_trimmed_line(block_str.as_bytes(), |line| {
                    let sc = scratch.get_or_insert_with(|| ParserScratch::for_tokens(4096));
                    if let Some(v) = per_line(line, 0, meta, sc) {
                        out.push(v);
                    }
                });
            }
        })
    }

    pub fn block_query_any<T, F: FnMut(&str, usize, &DocMeta, &mut ParserScratch) -> Option<T>>(
        &self,
        query_sigs: &[JsonSig512],
        mask: Option<&JsonMask>,
        per_line: F,
    ) -> Result<(Vec<T>, PackQueryStats), PackError> {
        self.block_query_mode(PruneMode::Any(query_sigs), mask, per_line)
    }

    pub fn block_query_conj<T, F: FnMut(&str, usize, &DocMeta, &mut ParserScratch) -> Option<T>>(
        &self,
        query_sigs: &[JsonSig512],
        mask: Option<&JsonMask>,
        per_line: F,
    ) -> Result<(Vec<T>, PackQueryStats), PackError> {
        self.block_query_mode(PruneMode::Conj(query_sigs), mask, per_line)
    }

    /// Quorum NDJSON block query keeping blocks matching at least `min_matched` out of
    /// `query_sigs.len()` 512-bit query signatures via 64-lane vertical `CSA64` sieving.
    pub fn block_query_quorum<
        T,
        F: FnMut(&str, usize, &DocMeta, &mut ParserScratch) -> Option<T>,
    >(
        &self,
        query_sigs: &[JsonSig512],
        min_matched: usize,
        mask: Option<&JsonMask>,
        per_line: F,
    ) -> Result<(Vec<T>, PackQueryStats), PackError> {
        self.block_query_mode(PruneMode::Quorum(query_sigs, min_matched), mask, per_line)
    }

    /// Error-tolerant / fuzzy NDJSON block query keeping blocks missing at most `max_missing_bits`
    /// out of `query_sig`'s 512-bit trigram positions.
    pub fn block_query_fuzzy<
        T,
        F: FnMut(&str, usize, &DocMeta, &mut ParserScratch) -> Option<T>,
    >(
        &self,
        query_sig: &JsonSig512,
        max_missing_bits: u32,
        mask: Option<&JsonMask>,
        per_line: F,
    ) -> Result<(Vec<T>, PackQueryStats), PackError> {
        self.block_query_mode(
            PruneMode::Fuzzy(query_sig, max_missing_bits),
            mask,
            per_line,
        )
    }

    /// Soundly prune `.tvj` NDJSON blocks via a compiled
    /// [`crate::bitmask_tape::BitmaskPredicateTape`] using Kleene dual-rail Bloom semantics
    /// (`0` false negatives under `NOT`/`XOR`/`ITE`, short-circuiting to `0` bytes read when
    /// `constraints` prove `UNSAT`).
    pub fn block_query_predicate_tape<
        T,
        F: FnMut(&str, usize, &DocMeta, &mut ParserScratch) -> Option<T>,
    >(
        &self,
        tape: &crate::bitmask_tape::BitmaskPredicateTape,
        atom_queries: &[JsonSig512],
        constraints: Option<&crate::bitmask_tape::PredicateConstraints<'_>>,
        mask: Option<&JsonMask>,
        per_line: F,
    ) -> Result<(Vec<T>, PackQueryStats), PackError> {
        self.block_query_mode(
            PruneMode::KleeneTape(tape, atom_queries, constraints),
            mask,
            per_line,
        )
    }
}

#[derive(Clone, Copy)]
enum PruneMode<'a> {
    Any(&'a [JsonSig512]),
    Conj(&'a [JsonSig512]),
    Quorum(&'a [JsonSig512], usize),
    Fuzzy(&'a JsonSig512, u32),
    KleeneTape(
        &'a crate::bitmask_tape::BitmaskPredicateTape,
        &'a [JsonSig512],
        Option<&'a crate::bitmask_tape::PredicateConstraints<'a>>,
    ),
}
