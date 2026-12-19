// SPDX-License-Identifier: Apache-2.0

//! Unified Tesla-Venturi-JSONC adaptive query router (`AdaptiveQuery`).
//!
//! Eliminates manual engine selection between RFC 8259 JSON, JSONC, Tesla byte-level
//! diodic filtering, Venturi single-pass columnar projection, and `LazyOndemand` Subtree
//! Vaulting:
//!
//! 1. **Rule 0 (JSONC Auto-Fallback):** Pays ~0 overhead (`has_leading_jsonc`) on valid JSON;
//!    on a leading BOM/`//`/`/*` or speculative syntax failure with `is_jsonc_candidate`, strips
//!    comments/BOM/trailing commas in-place and re-routes automatically with exact 1-based diagnostics.
//! 2. **Rule 1 (Topology Detection):** Classifies root arrays / pretty-printed multi-line streams
//!    to [`EngineRoute::StreamVault`], or newline-delimited objects to NDJSON calibration.
//! 3. **Rule 2 (Pilot Selectivity Calibration):** Evaluates the first 64 lines (~4–12 KiB in L1D)
//!    across filter predicates, chooses the rarest conjunctive predicate atom, and engages
//!    [`EngineRoute::TeslaDiode`] (`128 KiB` L2-resident chunks + `\u`-safe [`JsonMask`]) when hit
//!    ratio `<= bypass_threshold` (default `0.20`), automatically bypassing Tesla into
//!    [`EngineRoute::VenturiLaminar`] otherwise.

use super::batch::{ColumnBatch, SelectionMask};
use super::plan::ProjectionPlan;
use super::projector::{
    ProjectorConfig, project_ndjson_par_core, project_ndjson_with_config,
    project_ndjson_with_config_bytes, project_stream_with_config,
};
use crate::byte_scan::trim_ndjson_line;
use crate::index_parser::ParserScratch;
use crate::jsonc::{AutoFormat, has_leading_jsonc, is_jsonc_candidate, strip_jsonc_in_place};
use crate::parser::JsonParseError;
use crate::tesla::{JsonMask, cut_ndjson_units, memchr_newline, merge_buckets};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::vec::Vec;

const TESLA_CHUNK_BYTES: usize = 128 * 1024;
const PILOT_MAX_LINES: usize = 64;
const PAR_MIN_BYTES: usize = 256 * 1024;

/// Selected execution engine reported by [`AdaptiveQuery`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngineRoute {
    /// Tesla SIMD line prefilter (`JsonMask` on predicate `predicate_idx`) feeding Venturi batching.
    TeslaDiode { predicate_idx: usize },
    /// Full single-pass Venturi columnar projection (automatic Tesla bypass on dense filters).
    VenturiLaminar,
    /// `LazyOndemand` + BMI2/`popcnt` Subtree Vaulting for pretty-printed JSON or root `[...]` arrays.
    StreamVault,
}

/// Telemetry and format summary returned by [`AdaptiveQuery`] executions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AdaptiveStats {
    pub route: Option<EngineRoute>,
    pub format: AutoFormat,
    pub pilot_lines: usize,
    pub pilot_hits: usize,
    pub rows_matched: usize,
}

#[derive(Clone, Copy)]
enum AdaptivePred<'a> {
    StrEq {
        pointer: &'a str,
        value: &'a str,
        col: Option<usize>,
    },
    StrContains {
        pointer: &'a str,
        needle: &'a str,
        col: Option<usize>,
    },
    I64Gt {
        pointer: &'a str,
        bound: i64,
        col: Option<usize>,
    },
    I64Range {
        pointer: &'a str,
        min: i64,
        max: i64,
        col: Option<usize>,
    },
    U64Eq {
        pointer: &'a str,
        value: u64,
        col: Option<usize>,
    },
}

/// Adaptive Tesla-Venturi-JSONC query planner and executor over a compiled [`ProjectionPlan`].
pub struct AdaptiveQuery<'a> {
    plan: &'a ProjectionPlan,
    preds: Vec<AdaptivePred<'a>>,
    bypass_threshold: f64,
    assume_unescaped_ascii: bool,
    cfg: ProjectorConfig,
}

#[inline]
fn is_clean_mask_ascii(bytes: &[u8]) -> bool {
    !bytes.is_empty()
        && bytes
            .iter()
            .all(|&b| (0x20..=0x7E).contains(&b) && b != b'"' && b != b'\\' && b != b'/')
}

fn compile_pred_mask(pred: &AdaptivePred<'_>, assume_unescaped: bool) -> Option<JsonMask> {
    let mut stack = [0u8; 258];
    let atom: &[u8] = match *pred {
        AdaptivePred::StrEq { value, .. } => {
            let vb = value.as_bytes();
            if !is_clean_mask_ascii(vb) || vb.len() + 2 > 256 {
                return None;
            }
            stack[0] = b'"';
            stack[1..1 + vb.len()].copy_from_slice(vb);
            stack[1 + vb.len()] = b'"';
            &stack[..vb.len() + 2]
        }
        AdaptivePred::StrContains { needle, .. } => {
            let nb = needle.as_bytes();
            if nb.len() < 2 || !is_clean_mask_ascii(nb) || nb.len() > 256 {
                return None;
            }
            nb
        }
        AdaptivePred::I64Gt { .. } | AdaptivePred::I64Range { .. } | AdaptivePred::U64Eq { .. } => {
            return None;
        }
    };
    if assume_unescaped {
        JsonMask::literal(atom)
    } else {
        JsonMask::any_literal(&[atom, br"\u"])
    }
}

fn is_stream_vault_topology(bytes: &[u8]) -> bool {
    let mut i = 0usize;
    while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b'\n' | b'\r') {
        i += 1;
    }
    if i >= bytes.len() {
        return false;
    }
    if bytes[i] == b'[' {
        return true;
    }
    let rest = &bytes[i..];
    let first_end = memchr_newline(rest).unwrap_or(rest.len());
    let first_trimmed = trim_ndjson_line(&rest[..first_end]);
    first_trimmed.last().copied() != Some(b'}')
}

fn pilot_window(bytes: &[u8], max_lines: usize) -> (&[u8], usize) {
    let mut pos = 0usize;
    let mut lines = 0usize;
    while pos < bytes.len() && lines < max_lines {
        let rel = memchr_newline(&bytes[pos..]).unwrap_or(bytes.len() - pos);
        let line = trim_ndjson_line(&bytes[pos..pos + rel]);
        pos += rel + usize::from(pos + rel < bytes.len());
        if !line.is_empty() {
            lines += 1;
        }
    }
    (&bytes[..pos], lines)
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn flush_survivors_batch(
    survivors: &mut Vec<u8>,
    surv_rows: &mut usize,
    plan: &ProjectionPlan,
    cfg: ProjectorConfig,
    scratch: &mut ParserScratch,
    batch: &mut ColumnBatch,
    preds: &[AdaptivePred<'_>],
    sel: &mut SelectionMask,
    on_matched: &mut impl FnMut(&ColumnBatch, &SelectionMask),
) -> Result<(), JsonParseError> {
    if survivors.is_empty() {
        *surv_rows = 0;
        return Ok(());
    }
    // SAFETY: `survivors` only receives lines from UTF-8-validated `unit_bytes`.
    let s = unsafe { core::str::from_utf8_unchecked(survivors.as_slice()) };
    project_ndjson_with_config(s, plan, cfg, scratch, batch, |b| {
        AdaptiveQuery::eval_preds_on(preds, b, sel);
        on_matched(b, sel);
    })?;
    survivors.clear();
    *surv_rows = 0;
    Ok(())
}

impl<'a> AdaptiveQuery<'a> {
    /// Construct an adaptive query over `plan` with default bypass threshold (`0.20`) and
    /// `\uXXXX`-safe string masks.
    pub fn new(plan: &'a ProjectionPlan) -> Self {
        Self {
            plan,
            preds: Vec::new(),
            bypass_threshold: 0.20,
            assume_unescaped_ascii: false,
            cfg: ProjectorConfig {
                unique_keys_early_exit: true,
                ..ProjectorConfig::default()
            },
        }
    }

    pub fn where_str_eq(mut self, pointer: &'a str, value: &'a str) -> Self {
        let col = self.plan.col_index(pointer);
        self.preds.push(AdaptivePred::StrEq {
            pointer,
            value,
            col,
        });
        self
    }

    pub fn where_str_contains(mut self, pointer: &'a str, needle: &'a str) -> Self {
        let col = self.plan.col_index(pointer);
        self.preds.push(AdaptivePred::StrContains {
            pointer,
            needle,
            col,
        });
        self
    }

    pub fn where_i64_gt(mut self, pointer: &'a str, bound: i64) -> Self {
        let col = self.plan.col_index(pointer);
        self.preds.push(AdaptivePred::I64Gt {
            pointer,
            bound,
            col,
        });
        self
    }

    pub fn where_i64_range(mut self, pointer: &'a str, min: i64, max: i64) -> Self {
        let col = self.plan.col_index(pointer);
        self.preds.push(AdaptivePred::I64Range {
            pointer,
            min,
            max,
            col,
        });
        self
    }

    pub fn where_u64_eq(mut self, pointer: &'a str, value: u64) -> Self {
        let col = self.plan.col_index(pointer);
        self.preds.push(AdaptivePred::U64Eq {
            pointer,
            value,
            col,
        });
        self
    }

    /// Set the pilot hit-ratio cutoff above which Tesla prefiltering is bypassed directly to
    /// [`EngineRoute::VenturiLaminar`] (default `0.20`, clamped to `0.0..=1.0`).
    pub fn tesla_bypass_threshold(mut self, max_hit_ratio: f64) -> Self {
        self.bypass_threshold = max_hit_ratio.clamp(0.0, 1.0);
        self
    }

    /// Opt out of the fallback `\u` mask branch when the input is known not to contain Unicode
    /// escape sequences matching a filtered ASCII literal.
    pub fn assume_unescaped_ascii(mut self, yes: bool) -> Self {
        self.assume_unescaped_ascii = yes;
        self
    }

    /// Configure whether projected keys are assumed unique per object for early exit (default `true`).
    pub fn unique_keys(mut self, yes: bool) -> Self {
        self.cfg.unique_keys_early_exit = yes;
        self
    }

    fn eval_preds_on(preds: &[AdaptivePred<'_>], batch: &ColumnBatch, sel: &mut SelectionMask) {
        sel.reset_all(batch.len());
        for p in preds {
            match *p {
                AdaptivePred::StrEq {
                    col: Some(c),
                    value,
                    ..
                } => {
                    batch.filter_str_eq(c, value, sel);
                }
                AdaptivePred::StrContains {
                    col: Some(c),
                    needle,
                    ..
                } => {
                    batch.filter_str_contains(c, needle, sel);
                }
                AdaptivePred::I64Gt {
                    col: Some(c),
                    bound,
                    ..
                } => {
                    batch.filter_i64_gt(c, bound, sel);
                }
                AdaptivePred::I64Range {
                    col: Some(c),
                    min,
                    max,
                    ..
                } => {
                    batch.filter_i64_between(c, min, max, sel);
                }
                AdaptivePred::U64Eq {
                    col: Some(c),
                    value,
                    ..
                } => {
                    batch.filter_u64_eq(c, value, sel);
                }
                AdaptivePred::StrEq { col: None, .. }
                | AdaptivePred::StrContains { col: None, .. }
                | AdaptivePred::I64Gt { col: None, .. }
                | AdaptivePred::I64Range { col: None, .. }
                | AdaptivePred::U64Eq { col: None, .. } => {
                    let _ = match *p {
                        AdaptivePred::StrEq { pointer, .. }
                        | AdaptivePred::StrContains { pointer, .. }
                        | AdaptivePred::I64Gt { pointer, .. }
                        | AdaptivePred::I64Range { pointer, .. }
                        | AdaptivePred::U64Eq { pointer, .. } => pointer,
                    };
                    sel.reset_none(batch.len());
                    return;
                }
            }
        }
    }

    fn classify_route(&self, bytes: &[u8]) -> (EngineRoute, Option<JsonMask>, usize, usize) {
        if is_stream_vault_topology(bytes) {
            return (EngineRoute::StreamVault, None, 0, 0);
        }
        let (pilot, pilot_lines) = pilot_window(bytes, PILOT_MAX_LINES);
        if pilot_lines == 0 {
            return (EngineRoute::VenturiLaminar, None, 0, 0);
        }
        let mut best: Option<(usize, usize, JsonMask)> = None;
        for (idx, pred) in self.preds.iter().enumerate() {
            let Some(mask) = compile_pred_mask(pred, self.assume_unescaped_ascii) else {
                continue;
            };
            let hits = mask.count_decided_lines(pilot);
            if best.as_ref().is_none_or(|b| hits < b.1) {
                best = Some((idx, hits, mask));
                if hits == 0 {
                    break;
                }
            }
        }
        match best {
            Some((idx, hits, mask))
                if (hits as f64) <= (pilot_lines as f64) * self.bypass_threshold =>
            {
                (
                    EngineRoute::TeslaDiode { predicate_idx: idx },
                    Some(mask),
                    pilot_lines,
                    hits,
                )
            }
            other => (
                EngineRoute::VenturiLaminar,
                None,
                pilot_lines,
                other.map_or(pilot_lines, |b| b.1),
            ),
        }
    }

    fn execute_seq_core<const CHECK_UTF8: bool, F: FnMut(&ColumnBatch, &SelectionMask)>(
        &self,
        bytes: &[u8],
        on_batch: &mut F,
    ) -> Result<AdaptiveStats, JsonParseError> {
        if bytes
            .iter()
            .all(|&b| matches!(b, b' ' | b'\t' | b'\n' | b'\r'))
            || self.plan.is_empty()
        {
            if CHECK_UTF8 {
                let _ = crate::utf8::validate_utf8_str(bytes)?;
            }
            return Ok(AdaptiveStats::default());
        }
        let (route, mask_opt, pilot_lines, pilot_hits) = self.classify_route(bytes);
        let mut rows_matched = 0usize;
        let mut sel = SelectionMask::default();
        match route {
            EngineRoute::StreamVault => {
                let s = if CHECK_UTF8 {
                    crate::utf8::validate_utf8_str(bytes)?
                } else {
                    unsafe { core::str::from_utf8_unchecked(bytes) }
                };
                crate::pool::with_tls_scratch(|sc| {
                    crate::pool::with_tls_batch(self.plan, self.cfg.effective_batch_rows(), |b| {
                        project_stream_with_config(s, self.plan, self.cfg, sc, b, |batch| {
                            Self::eval_preds_on(&self.preds, batch, &mut sel);
                            rows_matched += sel.count_ones();
                            on_batch(batch, &sel);
                        })
                    })
                })?;
            }
            EngineRoute::VenturiLaminar => {
                crate::pool::with_tls_scratch(|sc| {
                    crate::pool::with_tls_batch(self.plan, self.cfg.effective_batch_rows(), |b| {
                        let mut cb = |batch: &ColumnBatch| {
                            Self::eval_preds_on(&self.preds, batch, &mut sel);
                            rows_matched += sel.count_ones();
                            on_batch(batch, &sel);
                        };
                        if CHECK_UTF8 {
                            project_ndjson_with_config_bytes(
                                bytes, self.plan, self.cfg, sc, b, &mut cb,
                            )
                        } else {
                            let s = unsafe { core::str::from_utf8_unchecked(bytes) };
                            project_ndjson_with_config(s, self.plan, self.cfg, sc, b, &mut cb)
                        }
                    })
                })?;
            }
            EngineRoute::TeslaDiode { .. } => {
                let mask = mask_opt.as_ref().unwrap();
                let batch_rows = self.cfg.effective_batch_rows();
                crate::pool::with_tls_scratch(|sc| {
                    crate::pool::with_tls_batch(self.plan, batch_rows, |batch| {
                        let mut survivors = Vec::with_capacity(8192);
                        let mut surv_rows = 0usize;
                        let mut err_out: Option<JsonParseError> = None;
                        let mut start = 0usize;
                        while start < bytes.len() {
                            let approx = (start + TESLA_CHUNK_BYTES).min(bytes.len());
                            let end = if approx < bytes.len() {
                                memchr_newline(&bytes[approx..])
                                    .map_or(bytes.len(), |nl| approx + nl + 1)
                            } else {
                                bytes.len()
                            };
                            let unit = &bytes[start..end];
                            start = end;
                            if CHECK_UTF8 {
                                crate::utf8::validate_utf8_str(unit)?;
                            }
                            mask.for_each_matching_line(unit, |line, _| {
                                if err_out.is_some() {
                                    return;
                                }
                                survivors.extend_from_slice(line);
                                survivors.push(b'\n');
                                surv_rows += 1;
                                if surv_rows >= batch_rows
                                    && let Err(e) = flush_survivors_batch(
                                        &mut survivors,
                                        &mut surv_rows,
                                        self.plan,
                                        self.cfg,
                                        sc,
                                        batch,
                                        &self.preds,
                                        &mut sel,
                                        &mut |b, sm| {
                                            rows_matched += sm.count_ones();
                                            on_batch(b, sm);
                                        },
                                    )
                                {
                                    err_out = Some(e);
                                }
                            });
                            if let Some(e) = err_out {
                                return Err(e);
                            }
                        }
                        flush_survivors_batch(
                            &mut survivors,
                            &mut surv_rows,
                            self.plan,
                            self.cfg,
                            sc,
                            batch,
                            &self.preds,
                            &mut sel,
                            &mut |b, sm| {
                                rows_matched += sm.count_ones();
                                on_batch(b, sm);
                            },
                        )
                    })
                })?;
            }
        }
        Ok(AdaptiveStats {
            route: Some(route),
            format: AutoFormat::Json,
            pilot_lines,
            pilot_hits,
            rows_matched,
        })
    }

    /// Execute the adaptive query on `&str`, stripping JSONC automatically when present.
    pub fn execute<F: FnMut(&ColumnBatch, &SelectionMask)>(
        &self,
        input: &str,
        mut on_batch: F,
    ) -> Result<AdaptiveStats, JsonParseError> {
        let bytes = input.as_bytes();
        if !has_leading_jsonc(bytes) {
            match self.execute_seq_core::<false, F>(bytes, &mut on_batch) {
                Ok(st) => return Ok(st),
                Err(e) if !is_jsonc_candidate(bytes) => return Err(e),
                Err(_) => {}
            }
        }
        let mut owned = bytes.to_vec();
        strip_jsonc_in_place(&mut owned)?;
        let mut st = self.execute_seq_core::<false, F>(&owned, &mut on_batch)?;
        st.format = AutoFormat::Jsonc;
        Ok(st)
    }

    /// Execute the adaptive query sequentially on raw UTF-8 `&[u8]`, fusing or validating UTF-8
    /// per chunk and falling back to JSONC normalization automatically when comments or trailing
    /// commas exist.
    pub fn execute_bytes<F: FnMut(&ColumnBatch, &SelectionMask)>(
        &self,
        bytes: &[u8],
        mut on_batch: F,
    ) -> Result<AdaptiveStats, JsonParseError> {
        if !has_leading_jsonc(bytes) {
            match self.execute_seq_core::<true, F>(bytes, &mut on_batch) {
                Ok(st) => return Ok(st),
                Err(e) if !is_jsonc_candidate(bytes) => return Err(e),
                Err(_) => {}
            }
        }
        let _ = crate::utf8::validate_utf8_str(bytes)?;
        let mut owned = bytes.to_vec();
        strip_jsonc_in_place(&mut owned)?;
        let mut st = self.execute_seq_core::<false, F>(&owned, &mut on_batch)?;
        st.format = AutoFormat::Jsonc;
        Ok(st)
    }

    fn execute_par_core<
        const CHECK_UTF8: bool,
        T: Send,
        F: Fn(&ColumnBatch, &SelectionMask) -> T + Sync,
    >(
        &self,
        bytes: &[u8],
        on_batch: &F,
    ) -> Result<(Vec<T>, AdaptiveStats), JsonParseError> {
        if bytes
            .iter()
            .all(|&b| matches!(b, b' ' | b'\t' | b'\n' | b'\r'))
            || self.plan.is_empty()
        {
            if CHECK_UTF8 {
                let _ = crate::utf8::validate_utf8_str(bytes)?;
            }
            return Ok((Vec::new(), AdaptiveStats::default()));
        }
        let (route, mask_opt, pilot_lines, pilot_hits) = self.classify_route(bytes);
        if matches!(route, EngineRoute::StreamVault)
            || bytes.len() < PAR_MIN_BYTES
            || crate::pool::effective_threads() <= 1
        {
            let mut results = Vec::new();
            let stats = self.execute_seq_core::<CHECK_UTF8, _>(bytes, &mut |b, sel| {
                results.push(on_batch(b, sel));
            })?;
            return Ok((results, stats));
        }

        match route {
            EngineRoute::VenturiLaminar => {
                let total_matched = AtomicUsize::new(0);
                let results = project_ndjson_par_core::<CHECK_UTF8, T, _>(
                    bytes,
                    self.plan,
                    &self.cfg,
                    |b| {
                        let mut sel = b.all_selected();
                        Self::eval_preds_on(&self.preds, b, &mut sel);
                        total_matched.fetch_add(sel.count_ones(), Ordering::Relaxed);
                        on_batch(b, &sel)
                    },
                )?;
                Ok((
                    results,
                    AdaptiveStats {
                        route: Some(route),
                        format: AutoFormat::Json,
                        pilot_lines,
                        pilot_hits,
                        rows_matched: total_matched.load(Ordering::Relaxed),
                    },
                ))
            }
            EngineRoute::TeslaDiode { .. } => {
                let mask = mask_opt.as_ref().unwrap();
                let batch_rows = self.cfg.effective_batch_rows();
                let units = cut_ndjson_units(bytes, TESLA_CHUNK_BYTES);
                let total_matched = AtomicUsize::new(0);
                let mapped = crate::pool::global_pool().par_map_indexed(
                    units.len(),
                    2,
                    &|idx,
                      tls: &mut Option<(ParserScratch, ColumnBatch, SelectionMask, Vec<u8>)>|
                     -> Result<(usize, Vec<T>), JsonParseError> {
                        let u = units[idx];
                        let chunk = &bytes[u.start..u.end];
                        if CHECK_UTF8 {
                            crate::utf8::validate_utf8_str(chunk)?;
                        }
                        let (sc, batch, sel, survivors) = tls.get_or_insert_with(|| {
                            (
                                ParserScratch::for_tokens(16 * 1024),
                                ColumnBatch::with_capacity(self.plan, batch_rows),
                                SelectionMask::default(),
                                Vec::with_capacity(8192),
                            )
                        });
                        batch.reconfigure(self.plan, batch_rows);
                        survivors.clear();
                        let mut surv_rows = 0usize;
                        let mut local = Vec::new();
                        let mut matched_here = 0usize;
                        let mut err_out: Option<JsonParseError> = None;
                        mask.for_each_matching_line(chunk, |line, _| {
                            if err_out.is_some() {
                                return;
                            }
                            survivors.extend_from_slice(line);
                            survivors.push(b'\n');
                            surv_rows += 1;
                            if surv_rows >= batch_rows
                                && let Err(e) = flush_survivors_batch(
                                    survivors,
                                    &mut surv_rows,
                                    self.plan,
                                    self.cfg,
                                    sc,
                                    batch,
                                    &self.preds,
                                    sel,
                                    &mut |b, sm| {
                                        matched_here += sm.count_ones();
                                        local.push(on_batch(b, sm));
                                    },
                                )
                            {
                                err_out = Some(e);
                            }
                        });
                        if let Some(e) = err_out {
                            return Err(e);
                        }
                        flush_survivors_batch(
                            survivors,
                            &mut surv_rows,
                            self.plan,
                            self.cfg,
                            sc,
                            batch,
                            &self.preds,
                            sel,
                            &mut |b, sm| {
                                matched_here += sm.count_ones();
                                local.push(on_batch(b, sm));
                            },
                        )?;
                        total_matched.fetch_add(matched_here, Ordering::Relaxed);
                        Ok((u.claim_idx, local))
                    },
                );
                let mut buckets = Vec::with_capacity(mapped.len());
                for r in mapped {
                    buckets.push(r?);
                }
                Ok((
                    merge_buckets(buckets),
                    AdaptiveStats {
                        route: Some(route),
                        format: AutoFormat::Json,
                        pilot_lines,
                        pilot_hits,
                        rows_matched: total_matched.load(Ordering::Relaxed),
                    },
                ))
            }
            EngineRoute::StreamVault => unreachable!(),
        }
    }

    /// Execute the adaptive query in parallel across cores over raw UTF-8 `&[u8]`, preserving
    /// document chunk order, validating UTF-8 cleanly, and falling back to JSONC normalization
    /// automatically when comments or trailing commas are present.
    pub fn execute_par_bytes<T: Send, F: Fn(&ColumnBatch, &SelectionMask) -> T + Sync>(
        &self,
        bytes: &[u8],
        on_batch: F,
    ) -> Result<(Vec<T>, AdaptiveStats), JsonParseError> {
        if !has_leading_jsonc(bytes) {
            match self.execute_par_core::<true, T, F>(bytes, &on_batch) {
                Ok(out) => return Ok(out),
                Err(e) if !is_jsonc_candidate(bytes) => return Err(e),
                Err(_) => {}
            }
        }
        let _ = crate::utf8::validate_utf8_str(bytes)?;
        let mut owned = bytes.to_vec();
        strip_jsonc_in_place(&mut owned)?;
        let (out, mut st) = self.execute_par_core::<false, T, F>(&owned, &on_batch)?;
        st.format = AutoFormat::Jsonc;
        Ok((out, st))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::venturi::{ColKind, ColSpec};
    use std::fmt::Write as _;

    #[test]
    fn adaptive_router_selects_tesla_venturi_jsonc_and_stream_vault() {
        let mut nd = String::new();
        let mut exp_err_ids = Vec::new();
        let mut exp_ok_lat_sum = 0i64;
        let mut exp_hyb_sum = 0i64;
        for i in 0..4_000u64 {
            let is_err = i % 200 == 42;
            let status = if is_err {
                "error"
            } else if i == 3 {
                // Verify zero false negatives on \uXXXX unicode escape matching `"error"`
                "err\\u006fr"
            } else {
                "ok"
            };
            let lat = ((i * 37 + 13) % 10_000) as i64;
            let has_nvme = i % 100 == 7;
            let msg = if has_nvme {
                "nvme0 timeout"
            } else {
                "healthy tick"
            };
            if is_err || i == 3 {
                exp_err_ids.push(i);
            } else {
                exp_ok_lat_sum += lat;
                if has_nvme {
                    exp_hyb_sum += lat;
                }
            }
            let _ = writeln!(
                nd,
                "{{\"id\":{i},\"status\":\"{status}\",\"latency_us\":{lat},\"msg\":\"{msg}\"}}"
            );
        }

        // 1) Sparse filter -> TeslaDiode + unicode escape match preserved
        let plan_sel = ProjectionPlan::compile(&[
            ColSpec {
                pointer: "/status",
                kind: ColKind::DictStr,
            },
            ColSpec {
                pointer: "/id",
                kind: ColKind::U64,
            },
        ])
        .unwrap();
        let mut got_ids = Vec::new();
        let st_sparse = AdaptiveQuery::new(&plan_sel)
            .where_str_eq("/status", "error")
            .execute_bytes(nd.as_bytes(), |b, sel| {
                b.collect_u64(1, sel, &mut got_ids);
            })
            .unwrap();
        assert_eq!(
            st_sparse.route,
            Some(EngineRoute::TeslaDiode { predicate_idx: 0 })
        );
        assert_eq!(st_sparse.format, AutoFormat::Json);
        assert_eq!(got_ids, exp_err_ids);

        // Parallel sparse parity
        let (par_ids, st_sparse_par) = AdaptiveQuery::new(&plan_sel)
            .where_str_eq("/status", "error")
            .execute_par_bytes(nd.as_bytes(), |b, sel| {
                let mut v = Vec::new();
                b.collect_u64(1, sel, &mut v);
                v
            })
            .unwrap();
        assert_eq!(
            st_sparse_par.route,
            Some(EngineRoute::TeslaDiode { predicate_idx: 0 })
        );
        assert_eq!(
            par_ids.into_iter().flatten().collect::<Vec<_>>(),
            exp_err_ids
        );

        // 2) Dense filter (`status == "ok"`, ~99.5%) -> automatic bypass to VenturiLaminar
        let plan_lat = ProjectionPlan::compile(&[
            ColSpec {
                pointer: "/status",
                kind: ColKind::DictStr,
            },
            ColSpec {
                pointer: "/latency_us",
                kind: ColKind::I64,
            },
        ])
        .unwrap();
        let (par_dense, st_dense) = AdaptiveQuery::new(&plan_lat)
            .where_str_eq("/status", "ok")
            .execute_par_bytes(nd.as_bytes(), |b, sel| b.sum_i64(1, sel))
            .unwrap();
        assert_eq!(st_dense.route, Some(EngineRoute::VenturiLaminar));
        assert_eq!(par_dense.into_iter().sum::<i64>(), exp_ok_lat_sum);

        // 3) Conjunctive hybrid: `status == "ok"` (99.5%) AND `msg.contains("nvme0")` (1%)
        // -> pilot automatically selects predicate_idx 1 ("nvme0") for TeslaDiode!
        let plan_hyb = ProjectionPlan::compile(&[
            ColSpec {
                pointer: "/status",
                kind: ColKind::DictStr,
            },
            ColSpec {
                pointer: "/msg",
                kind: ColKind::RawStr,
            },
            ColSpec {
                pointer: "/latency_us",
                kind: ColKind::I64,
            },
        ])
        .unwrap();
        let (par_hyb, st_hyb) = AdaptiveQuery::new(&plan_hyb)
            .where_str_eq("/status", "ok")
            .where_str_contains("/msg", "nvme0")
            .execute_par_bytes(nd.as_bytes(), |b, sel| b.sum_i64(2, sel))
            .unwrap();
        assert_eq!(
            st_hyb.route,
            Some(EngineRoute::TeslaDiode { predicate_idx: 1 })
        );
        assert_eq!(par_hyb.into_iter().sum::<i64>(), exp_hyb_sum);

        // 4) Rule 0: JSONC automatic detection & fallback (both leading & mid-document comments + trailing commas)
        let jsonc_doc = "\u{feff}// config log\n{\"id\": 1, \"status\": \"error\",}\n{\"id\": 2, /* mid */ \"status\": \"ok\", \"extra\": [1,],}\n{\"id\": 3, \"status\": \"error\",}\n";
        let mut jc_ids = Vec::new();
        let st_jc = AdaptiveQuery::new(&plan_sel)
            .where_str_eq("/status", "error")
            .execute_bytes(jsonc_doc.as_bytes(), |b, sel| {
                b.collect_u64(1, sel, &mut jc_ids);
            })
            .unwrap();
        assert_eq!(st_jc.format, AutoFormat::Jsonc);
        assert_eq!(jc_ids, vec![1, 3]);

        // Mid-document JSONC (not at byte 0 -> speculative fail triggers is_jsonc_candidate)
        let mid_jsonc =
            "{\"id\": 7, \"status\": \"ok\",}\n{\"id\": 8, /* c */ \"status\": \"error\"}\n";
        let mut mid_ids = Vec::new();
        let st_mid = AdaptiveQuery::new(&plan_sel)
            .where_str_eq("/status", "error")
            .execute_bytes(mid_jsonc.as_bytes(), |b, sel| {
                b.collect_u64(1, sel, &mut mid_ids);
            })
            .unwrap();
        assert_eq!(st_mid.format, AutoFormat::Jsonc);
        assert_eq!(mid_ids, vec![8]);

        // 5) Root array -> StreamVault
        let arr_doc = r#"[{"id":10,"status":"error"},{"id":20,"status":"ok"}]"#;
        let mut arr_ids = Vec::new();
        let st_arr = AdaptiveQuery::new(&plan_sel)
            .where_str_eq("/status", "error")
            .execute_bytes(arr_doc.as_bytes(), |b, sel| {
                b.collect_u64(1, sel, &mut arr_ids);
            })
            .unwrap();
        assert_eq!(st_arr.route, Some(EngineRoute::StreamVault));
        assert_eq!(arr_ids, vec![10]);

        // 6) Invalid UTF-8 rejected in both TeslaDiode and VenturiLaminar routes
        assert!(
            AdaptiveQuery::new(&plan_sel)
                .where_str_eq("/status", "error")
                .execute_bytes(b"{\"id\":1,\"status\":\"ok\",\"x\":\"\xFF\"}\n", |_, _| {})
                .is_err()
        );
        assert!(
            AdaptiveQuery::new(&plan_sel)
                .where_str_eq("/status", "ok")
                .execute_bytes(b"{\"id\":1,\"status\":\"ok\",\"x\":\"\x80\"}\n", |_, _| {})
                .is_err()
        );
    }
}
