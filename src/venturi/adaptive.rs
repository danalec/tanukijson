// SPDX-License-Identifier: AGPL-3.0-only

//! Adaptive Tesla-Venturi-JSONC query router (`AdaptiveQuery`).
//!
//! Routes queries automatically across pre-strip document rejection ([`EngineRoute::TeslaDocReject`]),
//! JSONC normalization (including survivor-only late strip on `/*`-free NDJSON), root-array
//! streaming ([`EngineRoute::StreamVault`]), and NDJSON pilot calibration between
//! [`EngineRoute::TeslaDiode`] and [`EngineRoute::VenturiLaminar`].

use super::batch::{ColumnBatch, SelectionMask};
use super::plan::ProjectionPlan;
use super::projector::{
    ProjectorConfig, project_ndjson_par_core, project_ndjson_with_config,
    project_ndjson_with_config_bytes, project_stream_with_config,
};
use crate::byte_scan::{skip_ws, trim_ndjson_line};
use crate::index_parser::ParserScratch;
use crate::jsonc::{AutoFormat, is_jsonc_candidate, strip_jsonc_in_place};
use crate::parser::JsonParseError;
use crate::tesla::{
    DEFAULT_PAR_CHUNK_BYTES, DocProbeOutcome, JsonMask, NibblePrefilter, count_newlines_simd,
    cut_ndjson_units, is_doc_prefilter_literal, memchr_newline, merge_buckets,
};
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use std::vec::Vec;

const TESLA_CHUNK_BYTES: usize = DEFAULT_PAR_CHUNK_BYTES;
const PILOT_WINDOW_BYTES: usize = 8 * 1024;
const PAR_MIN_BYTES: usize = 256 * 1024;

/// Single-read header classification register (`G0`: 1 prefix scan, reused by all downstream gates).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct HeaderFlags(u8);

impl HeaderFlags {
    const EMPTY: u8 = 1 << 0;
    const LEADING_JSONC: u8 = 1 << 1;
    const STREAM_VAULT: u8 = 1 << 2;

    #[inline(always)]
    fn is_empty(self) -> bool {
        (self.0 & Self::EMPTY) != 0
    }
    #[inline(always)]
    fn is_leading_jsonc(self) -> bool {
        (self.0 & Self::LEADING_JSONC) != 0
    }
    #[inline(always)]
    fn is_stream_vault(self) -> bool {
        (self.0 & Self::STREAM_VAULT) != 0
    }
}

#[inline(always)]
fn trim_line_ascii(line: &[u8]) -> &[u8] {
    let mut s = trim_ndjson_line(line);
    while let Some(&b) = s.last()
        && matches!(b, b' ' | b'\t' | b'\r')
    {
        s = &s[..s.len() - 1];
    }
    s
}

/// Decode `{ empty, leading_jsonc, stream_vault }` in a single prefix probe (`G0`).
#[inline]
fn probe_header(bytes: &[u8]) -> HeaderFlags {
    if bytes.is_empty() {
        return HeaderFlags(HeaderFlags::EMPTY);
    }
    if bytes.len() >= 3 && bytes[0] == 0xEF && bytes[1] == 0xBB && bytes[2] == 0xBF {
        return HeaderFlags(HeaderFlags::LEADING_JSONC);
    }
    let i = if matches!(bytes[0], b' ' | b'\t' | b'\n' | b'\r') {
        skip_ws(bytes, 0)
    } else {
        0
    };
    if i >= bytes.len() {
        return HeaderFlags(HeaderFlags::EMPTY);
    }
    match bytes[i] {
        b'/' => HeaderFlags(HeaderFlags::LEADING_JSONC),
        b'[' => HeaderFlags(HeaderFlags::STREAM_VAULT),
        _ => {
            let rest = &bytes[i..];
            let first_end = memchr_newline(rest).unwrap_or(rest.len());
            let first_trimmed = trim_line_ascii(&rest[..first_end]);
            if first_trimmed.last().copied() != Some(b'}') {
                HeaderFlags(HeaderFlags::STREAM_VAULT)
            } else {
                HeaderFlags(0)
            }
        }
    }
}

/// Detect whether a `/*`-free JSONC payload is line-oriented NDJSON (each non-comment line is a
/// complete `{...}` object, possibly with trailing `,}` or inline `//` comment).
fn is_line_only_jsonc_ndjson(bytes: &[u8]) -> bool {
    let mut pos = if bytes.len() >= 3 && bytes[0] == 0xEF && bytes[1] == 0xBB && bytes[2] == 0xBF {
        3
    } else {
        0
    };
    while pos < bytes.len() {
        let rel = memchr_newline(&bytes[pos..]).unwrap_or(bytes.len() - pos);
        let line = trim_line_ascii(&bytes[pos..pos + rel]);
        pos += rel + usize::from(pos + rel < bytes.len());
        if line.is_empty() || line.starts_with(b"//") {
            continue;
        }
        if line[0] != b'{' {
            return false;
        }
        let mut eff_end = line.len();
        let mut in_str = false;
        let mut k = 0usize;
        while k < line.len() {
            match line[k] {
                b'\\' if in_str => k += 2,
                b'"' => {
                    in_str = !in_str;
                    k += 1;
                }
                b'/' if !in_str && k + 1 < line.len() && line[k + 1] == b'/' => {
                    eff_end = k;
                    break;
                }
                _ => k += 1,
            }
        }
        let code = trim_line_ascii(&line[..eff_end]);
        return code.last().copied() == Some(b'}');
    }
    false
}

/// Selected execution engine reported by [`AdaptiveQuery`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngineRoute {
    /// Document-level Tesla rejection before Rule 0 (JSONC strip), copying, or Stage-1 parsing.
    TeslaDocReject { predicate_idx: usize },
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

/// Discounted Kantorovich-UCB1 adaptive multi-arm strategy router (distilled from `bpath-qft`
/// and `bpath-rs/bpath-geom`), balancing exponentially-discounted empirical efficiency,
/// UCB1 exploration, and Kantorovich crowding penalties across non-stationary NDJSON streams.
#[derive(Clone, Debug)]
pub struct KantorovichUcb1Router {
    num_arms: usize,
    gamma: f64,
    tau0: f64,
    c_ucb: f64,
    lambda_kant: f64,
    cost_ref: f64,
    mu0: Vec<f64>,
    pulls: Vec<f64>,
    rewards: Vec<f64>,
    total_updates: u64,
}

impl KantorovichUcb1Router {
    /// Construct a router over `num_arms >= 1` strategies with discount `0 < gamma <= 1`,
    /// prior weight `tau0 > 0`, exploration `c_ucb >= 0`, crowding penalty `lambda_kant >= 0`,
    /// reference cost `cost_ref > 0`, and optional per-arm priors `priors`.
    pub fn new(
        num_arms: usize,
        gamma: f64,
        tau0: f64,
        c_ucb: f64,
        lambda_kant: f64,
        cost_ref: f64,
        priors: Option<&[f64]>,
    ) -> Result<Self, &'static str> {
        if num_arms == 0 {
            return Err("KantorovichUcb1Router requires num_arms >= 1");
        }
        if !(0.0 < gamma && gamma <= 1.0)
            || !tau0.is_finite()
            || tau0 <= 0.0
            || !c_ucb.is_finite()
            || c_ucb < 0.0
            || !lambda_kant.is_finite()
            || lambda_kant < 0.0
            || !cost_ref.is_finite()
            || cost_ref <= 0.0
        {
            return Err("invalid KantorovichUcb1Router hyperparameters");
        }
        let mu0 = match priors {
            Some(p) => {
                if p.len() != num_arms || !p.iter().all(|x| x.is_finite()) {
                    return Err("priors length must equal num_arms with finite values");
                }
                p.to_vec()
            }
            None => vec![0.5; num_arms],
        };
        Ok(Self {
            num_arms,
            gamma,
            tau0,
            c_ucb,
            lambda_kant,
            cost_ref,
            mu0,
            pulls: vec![0.0; num_arms],
            rewards: vec![0.0; num_arms],
            total_updates: 0,
        })
    }

    /// Default non-stationary stream router (`gamma = 0.90`, `tau0 = 1.0`, `c_ucb = 0.18`,
    /// `lambda_kant = 0.05`, `cost_ref = 1.0`).
    pub fn with_defaults(num_arms: usize) -> Result<Self, &'static str> {
        Self::new(num_arms, 0.90, 1.0, 0.18, 0.05, 1.0, None)
    }

    #[inline]
    #[must_use]
    pub fn num_arms(&self) -> usize {
        self.num_arms
    }

    #[inline]
    #[must_use]
    pub fn total_updates(&self) -> u64 {
        self.total_updates
    }

    #[inline]
    #[must_use]
    pub fn pulls(&self) -> &[f64] {
        &self.pulls
    }

    /// Compute current Kantorovich-UCB1 acquisition scores across all arms.
    #[must_use]
    pub fn scores(&self, crowding_penalties: Option<&[f64]>) -> Vec<f64> {
        let tot_pulls: f64 = self.pulls.iter().sum();
        let fair_share = 1.0 / (self.num_arms as f64);
        let log_term = (2.0 + tot_pulls).ln();
        let mut out = Vec::with_capacity(self.num_arms);
        for a in 0..self.num_arms {
            let denom = self.tau0 + self.pulls[a];
            let mean_r = (self.tau0 * self.mu0[a] + self.rewards[a]) / denom;
            let bonus = self.c_ucb * (log_term / denom).sqrt();
            let phi_k = crowding_penalties
                .and_then(|cp| cp.get(a).copied())
                .unwrap_or_else(|| (self.pulls[a] / (tot_pulls + 1.0) - fair_share).max(0.0));
            out.push(mean_r + bonus - self.lambda_kant * phi_k);
        }
        out
    }

    /// Select the highest-scoring arm index `0..num_arms`.
    #[must_use]
    pub fn select_arm(&self, crowding_penalties: Option<&[f64]>) -> usize {
        let sc = self.scores(crowding_penalties);
        let (mut best_i, mut best_v) = (0usize, f64::NEG_INFINITY);
        for (i, &v) in sc.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        best_i
    }

    /// Apply exponential forgetting `gamma` and record `(reward, cost)` for `arm`.
    pub fn update(&mut self, arm: usize, reward: f64, cost: f64) {
        if arm >= self.num_arms || !reward.is_finite() || !cost.is_finite() {
            return;
        }
        for p in &mut self.pulls {
            *p *= self.gamma;
        }
        for r in &mut self.rewards {
            *r *= self.gamma;
        }
        self.pulls[arm] += 1.0;
        let norm_r = reward / (1.0 + 0.15 * (cost.max(0.0) / self.cost_ref)).sqrt();
        self.rewards[arm] += norm_r;
        self.total_updates += 1;
    }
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
    doc_reject_masks: Vec<(usize, u8, JsonMask)>,
    pred_masks: Vec<(usize, JsonMask)>,
    bypass_threshold: f64,
    assume_unescaped_ascii: bool,
    cfg: ProjectorConfig,
}

#[inline]
fn default_threshold_for_plan(n_cols: usize) -> f64 {
    if n_cols <= 2 {
        0.15
    } else if n_cols >= 5 {
        0.35
    } else {
        0.20
    }
}

#[inline]
fn compile_doc_reject_mask(literal: &[u8]) -> Option<(u8, JsonMask)> {
    if !is_doc_prefilter_literal(literal) {
        return None;
    }
    let mask = JsonMask::literal(literal)?;
    let rank = mask
        .branches()
        .first()
        .and_then(|b| b.singles.first())
        .map_or(255u8, |&(_, byte)| {
            crate::tesla::prefilter::JSON_PREFILTER_RANK[byte as usize]
        });
    Some((rank, mask))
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

/// Fixed 8 KiB L1D pilot window delimited with 1 `memrchr_newline` + 1 `count_newlines_simd`
/// (replaces up to 64 sequential `memchr_newline` calls).
fn pilot_window_l1d(bytes: &[u8]) -> (&[u8], usize) {
    if bytes.is_empty() {
        return (bytes, 0);
    }
    let cap = bytes.len().min(PILOT_WINDOW_BYTES);
    let end = if let Some(nl) = crate::tesla::prefilter::memrchr_newline(&bytes[..cap]) {
        nl + 1
    } else if cap < bytes.len() {
        memchr_newline(&bytes[cap..]).map_or(bytes.len(), |r| cap + r + 1)
    } else {
        bytes.len()
    };
    let window = &bytes[..end];
    let mut lines = count_newlines_simd(window);
    if window.last().copied() != Some(b'\n') && !trim_ndjson_line(window).is_empty() {
        lines += 1;
    }
    (window, lines)
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn flush_survivors_batch(
    strip_survivors: bool,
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
    if strip_survivors {
        strip_jsonc_in_place(survivors)?;
    }
    // SAFETY: `survivors` only receives lines from UTF-8-validated `unit_bytes`, and
    // `strip_jsonc_in_place` preserves UTF-8 validity.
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
    /// Construct an adaptive query over `plan` with plan-width-calibrated bypass threshold
    /// (`0.15` for `<= 2` cols, `0.20` for `3..=4` cols, `0.35` for `>= 5` cols) and
    /// `\uXXXX`-safe pre-compiled predicate masks.
    pub fn new(plan: &'a ProjectionPlan) -> Self {
        Self {
            plan,
            preds: Vec::new(),
            doc_reject_masks: Vec::new(),
            pred_masks: Vec::new(),
            bypass_threshold: default_threshold_for_plan(plan.len()),
            assume_unescaped_ascii: false,
            cfg: ProjectorConfig {
                unique_keys_early_exit: true,
                ..ProjectorConfig::default()
            },
        }
    }

    fn rebuild_pred_masks(&mut self) {
        self.pred_masks.clear();
        for (idx, pred) in self.preds.iter().enumerate() {
            if let Some(mask) = compile_pred_mask(pred, self.assume_unescaped_ascii) {
                self.pred_masks.push((idx, mask));
            }
        }
    }

    fn push_doc_reject_mask(&mut self, pred_idx: usize, literal: &[u8]) {
        if let Some((rank, mask)) = compile_doc_reject_mask(literal) {
            self.doc_reject_masks.push((pred_idx, rank, mask));
            self.doc_reject_masks.sort_by_key(|&(idx, r, _)| (r, idx));
        }
    }

    fn push_pred_mask(&mut self, pred_idx: usize) {
        if let Some(mask) = compile_pred_mask(&self.preds[pred_idx], self.assume_unescaped_ascii) {
            self.pred_masks.push((pred_idx, mask));
        }
    }

    pub fn where_str_eq(mut self, pointer: &'a str, value: &'a str) -> Self {
        let idx = self.preds.len();
        let col = self.plan.col_index(pointer);
        self.preds.push(AdaptivePred::StrEq {
            pointer,
            value,
            col,
        });
        if col.is_some() {
            self.push_doc_reject_mask(idx, value.as_bytes());
        }
        self.push_pred_mask(idx);
        self
    }

    pub fn where_str_contains(mut self, pointer: &'a str, needle: &'a str) -> Self {
        let idx = self.preds.len();
        let col = self.plan.col_index(pointer);
        self.preds.push(AdaptivePred::StrContains {
            pointer,
            needle,
            col,
        });
        if col.is_some() {
            self.push_doc_reject_mask(idx, needle.as_bytes());
        }
        self.push_pred_mask(idx);
        self
    }

    /// Sound single-pass fused document-level Tesla prefilter safe to run **before** Rule 0
    /// (`is_jsonc_candidate`, `strip_jsonc_in_place`), copying, or Stage-1 parsing.
    ///
    /// Reads `data` once (sharing the SIMD load bus for both the literal mask and `b'\\'` guard)
    /// and returns `Some(predicate_idx)` iff an eligible conjunctive string literal predicate is
    /// absent from `data` AND `data` contains no backslash (`\`). Guaranteed zero false negatives.
    #[inline]
    pub fn try_doc_reject(&self, data: &[u8]) -> Option<usize> {
        if data.is_empty() || self.plan.is_empty() || self.doc_reject_masks.is_empty() {
            return None;
        }
        for &(pred_idx, _, ref mask) in &self.doc_reject_masks {
            match mask.probe_doc_reject(data, b'\\') {
                DocProbeOutcome::Rejectable => return Some(pred_idx),
                DocProbeOutcome::HasGuardByte => return None,
                DocProbeOutcome::Matched => {}
            }
        }
        None
    }

    /// Single-pass parallel document-level Tesla rejection for large (`>= 256 KiB`) monolithic
    /// JSON/JSONC buffers, probing both the mask and `b'\\'` in ONE parallel pass over `256 KiB`
    /// chunks with overlap and early exit via `global_pool()`.
    fn try_doc_reject_par(&self, data: &[u8]) -> Option<usize> {
        if data.is_empty() || self.plan.is_empty() || self.doc_reject_masks.is_empty() {
            return None;
        }
        if data.len() < PAR_MIN_BYTES * 2 || crate::pool::effective_threads() <= 1 {
            return self.try_doc_reject(data);
        }
        let pool = crate::pool::global_pool();
        let chunk_sz = DEFAULT_PAR_CHUNK_BYTES;
        let n_chunks = data.len().div_ceil(chunk_sz);
        for &(pred_idx, _, ref mask) in &self.doc_reject_masks {
            let overlap = mask.max_shift();
            let flags = AtomicU8::new(0);
            let _ = pool.par_map_indexed(n_chunks, 2, &|i, _: &mut ()| {
                if flags.load(Ordering::Relaxed) != 0 {
                    return;
                }
                let start = i * chunk_sz;
                let end = (start + chunk_sz + overlap).min(data.len());
                match mask.probe_doc_reject(&data[start..end], b'\\') {
                    DocProbeOutcome::Rejectable => {}
                    DocProbeOutcome::Matched => {
                        flags.fetch_or(1, Ordering::Relaxed);
                    }
                    DocProbeOutcome::HasGuardByte => {
                        flags.fetch_or(2, Ordering::Relaxed);
                    }
                }
            });
            let f = flags.load(Ordering::Relaxed);
            if f == 0 {
                return Some(pred_idx);
            }
            if (f & 2) != 0 {
                return None;
            }
        }
        None
    }

    /// Convenience boolean wrapper around [`Self::try_doc_reject`] for external callers (such as
    /// `rgx`) that want to skip JSONC stripping, copying, or Stage-1 parsing on non-matching docs.
    #[inline]
    pub fn can_reject_document(&self, data: &[u8]) -> bool {
        self.try_doc_reject(data).is_some()
    }

    pub fn where_i64_gt(mut self, pointer: &'a str, bound: i64) -> Self {
        let idx = self.preds.len();
        let col = self.plan.col_index(pointer);
        self.preds.push(AdaptivePred::I64Gt {
            pointer,
            bound,
            col,
        });
        self.push_pred_mask(idx);
        self
    }

    pub fn where_i64_range(mut self, pointer: &'a str, min: i64, max: i64) -> Self {
        let idx = self.preds.len();
        let col = self.plan.col_index(pointer);
        self.preds.push(AdaptivePred::I64Range {
            pointer,
            min,
            max,
            col,
        });
        self.push_pred_mask(idx);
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

    /// Override the automatic plan-width bypass threshold above which Tesla prefiltering is
    /// bypassed directly to [`EngineRoute::VenturiLaminar`] (clamped to `0.0..=1.0`).
    pub fn tesla_bypass_threshold(mut self, max_hit_ratio: f64) -> Self {
        self.bypass_threshold = max_hit_ratio.clamp(0.0, 1.0);
        self
    }

    /// Opt out of the fallback `\u` mask branch when the input is known not to contain Unicode
    /// escape sequences matching a filtered ASCII literal.
    pub fn assume_unescaped_ascii(mut self, yes: bool) -> Self {
        if self.assume_unescaped_ascii != yes {
            self.assume_unescaped_ascii = yes;
            self.rebuild_pred_masks();
        }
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

    fn classify_route_with_header<'m>(
        &'m self,
        bytes: &[u8],
        hdr: HeaderFlags,
    ) -> (EngineRoute, Option<&'m JsonMask>, usize, usize) {
        if hdr.is_stream_vault() {
            return (EngineRoute::StreamVault, None, 0, 0);
        }
        let (pilot, pilot_lines) = pilot_window_l1d(bytes);
        if pilot_lines == 0 {
            return (EngineRoute::VenturiLaminar, None, 0, 0);
        }
        let mut best: Option<(usize, usize, &'m JsonMask)> = None;
        for &(idx, ref mask) in &self.pred_masks {
            let hits = mask.count_decided_lines(pilot);
            if best.is_none_or(|b| hits < b.1) {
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

    #[inline(never)]
    fn execute_seq_core<const CHECK_UTF8: bool>(
        &self,
        bytes: &[u8],
        hdr: HeaderFlags,
        strip_survivors: bool,
        on_batch: &mut dyn FnMut(&ColumnBatch, &SelectionMask),
    ) -> Result<AdaptiveStats, JsonParseError> {
        if hdr.is_empty() || self.plan.is_empty() {
            if CHECK_UTF8 {
                let _ = crate::utf8::validate_utf8_str(bytes)?;
            }
            return Ok(AdaptiveStats::default());
        }
        let (route, mask_opt, pilot_lines, pilot_hits) =
            self.classify_route_with_header(bytes, hdr);
        self.run_seq_route::<CHECK_UTF8>(
            bytes,
            route,
            mask_opt,
            pilot_lines,
            pilot_hits,
            strip_survivors,
            on_batch,
        )
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn run_seq_route<const CHECK_UTF8: bool>(
        &self,
        bytes: &[u8],
        route: EngineRoute,
        mask_opt: Option<&JsonMask>,
        pilot_lines: usize,
        pilot_hits: usize,
        strip_survivors: bool,
        on_batch: &mut dyn FnMut(&ColumnBatch, &SelectionMask),
    ) -> Result<AdaptiveStats, JsonParseError> {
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
            EngineRoute::TeslaDocReject { .. } => {}
            EngineRoute::TeslaDiode { .. } => {
                let mask = mask_opt.unwrap();
                let batch_rows = self.cfg.effective_batch_rows();
                crate::pool::with_tls_scratch(|sc| {
                    crate::pool::with_tls_batch(self.plan, batch_rows, |batch| {
                        let mut survivors = Vec::new();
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
                            mask.for_each_matching_line(unit, |raw_line, _| {
                                if err_out.is_some() {
                                    return;
                                }
                                if survivors.capacity() == 0 {
                                    survivors.reserve(8192);
                                }
                                let line = if strip_survivors
                                    && raw_line.len() >= 3
                                    && raw_line[0] == 0xEF
                                    && raw_line[1] == 0xBB
                                    && raw_line[2] == 0xBF
                                {
                                    &raw_line[3..]
                                } else {
                                    raw_line
                                };
                                survivors.extend_from_slice(line);
                                survivors.push(b'\n');
                                surv_rows += 1;
                                if surv_rows >= batch_rows
                                    && let Err(e) = flush_survivors_batch(
                                        strip_survivors,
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
                            strip_survivors,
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
            format: if strip_survivors {
                AutoFormat::Jsonc
            } else {
                AutoFormat::Json
            },
            pilot_lines,
            pilot_hits,
            rows_matched,
        })
    }

    /// Check whether `bytes` is a `/*`-free line-oriented JSONC NDJSON whose pilot selects
    /// `TeslaDiode`, enabling zero-copy late-strip on L1D `survivors` only.
    fn try_late_strip_jsonc_route<'m>(
        &'m self,
        bytes: &[u8],
    ) -> Option<(EngineRoute, &'m JsonMask, usize, usize)> {
        if self.pred_masks.is_empty()
            || !is_line_only_jsonc_ndjson(bytes)
            || NibblePrefilter::new(b"/*").is_some_and(|pf| pf.matches(bytes))
        {
            return None;
        }
        let (route, mask_opt, pilot_lines, pilot_hits) =
            self.classify_route_with_header(bytes, HeaderFlags(0));
        if matches!(route, EngineRoute::TeslaDiode { .. }) {
            Some((route, mask_opt?, pilot_lines, pilot_hits))
        } else {
            None
        }
    }

    /// Execute the adaptive query on `&str`, rejecting non-matching documents before Rule 0
    /// (`is_jsonc_candidate` / `strip_jsonc_in_place` / Stage-1) whenever sound.
    pub fn execute<F: FnMut(&ColumnBatch, &SelectionMask)>(
        &self,
        input: &str,
        mut on_batch: F,
    ) -> Result<AdaptiveStats, JsonParseError> {
        let bytes = input.as_bytes();
        let hdr = probe_header(bytes);
        if hdr.is_empty() || self.plan.is_empty() {
            return Ok(AdaptiveStats::default());
        }
        if let Some(predicate_idx) = self.try_doc_reject(bytes) {
            return Ok(AdaptiveStats {
                route: Some(EngineRoute::TeslaDocReject { predicate_idx }),
                format: AutoFormat::Json,
                pilot_lines: 0,
                pilot_hits: 0,
                rows_matched: 0,
            });
        }
        if !hdr.is_leading_jsonc() {
            match self.execute_seq_core::<false>(bytes, hdr, false, &mut on_batch) {
                Ok(st) => return Ok(st),
                Err(e) if !is_jsonc_candidate(bytes) => return Err(e),
                Err(_) => {}
            }
        }
        if let Some((route, mask, pilot_lines, pilot_hits)) = self.try_late_strip_jsonc_route(bytes)
        {
            return self.run_seq_route::<false>(
                bytes,
                route,
                Some(mask),
                pilot_lines,
                pilot_hits,
                true,
                &mut on_batch,
            );
        }
        let mut owned = bytes.to_vec();
        strip_jsonc_in_place(&mut owned)?;
        let owned_hdr = probe_header(&owned);
        let mut st = self.execute_seq_core::<false>(&owned, owned_hdr, false, &mut on_batch)?;
        st.format = AutoFormat::Jsonc;
        Ok(st)
    }

    /// Build a [`KantorovichUcb1Router`] sized for this query's eligible [`EngineRoute`] arms
    /// (`0..pred_masks.len()` = `TeslaDiode` arms, last arm = `VenturiLaminar`).
    pub fn new_router(&self) -> KantorovichUcb1Router {
        KantorovichUcb1Router::with_defaults(self.pred_masks.len() + 1).unwrap()
    }

    /// Execute on `&str` using an online [`KantorovichUcb1Router`] to select between `TeslaDiode`
    /// predicate arms and `VenturiLaminar` in $O(1)$ without re-scanning an 8 KiB pilot window on
    /// every stream chunk, automatically adapting to selectivity regime shifts.
    pub fn execute_with_router<F: FnMut(&ColumnBatch, &SelectionMask)>(
        &self,
        input: &str,
        router: &mut KantorovichUcb1Router,
        on_batch: F,
    ) -> Result<AdaptiveStats, JsonParseError> {
        self.execute_bytes_core_with_router::<false, _>(input.as_bytes(), router, on_batch)
    }

    /// Execute on UTF-8 `&[u8]` using an online [`KantorovichUcb1Router`].
    pub fn execute_bytes_with_router<F: FnMut(&ColumnBatch, &SelectionMask)>(
        &self,
        bytes: &[u8],
        router: &mut KantorovichUcb1Router,
        on_batch: F,
    ) -> Result<AdaptiveStats, JsonParseError> {
        self.execute_bytes_core_with_router::<true, _>(bytes, router, on_batch)
    }

    fn execute_bytes_core_with_router<
        const CHECK_UTF8: bool,
        F: FnMut(&ColumnBatch, &SelectionMask),
    >(
        &self,
        bytes: &[u8],
        router: &mut KantorovichUcb1Router,
        mut on_batch: F,
    ) -> Result<AdaptiveStats, JsonParseError> {
        let hdr = probe_header(bytes);
        if hdr.is_empty() || self.plan.is_empty() {
            if CHECK_UTF8 {
                let _ = crate::utf8::validate_utf8_str(bytes)?;
            }
            return Ok(AdaptiveStats::default());
        }
        if let Some(predicate_idx) = self.try_doc_reject(bytes) {
            // Document rejected before Stage 1: reward corresponding Tesla arm if present!
            if let Some(arm) = self
                .pred_masks
                .iter()
                .position(|&(i, _)| i == predicate_idx)
                && arm < router.num_arms()
            {
                router.update(arm, 1.0, 0.05);
            }
            return Ok(AdaptiveStats {
                route: Some(EngineRoute::TeslaDocReject { predicate_idx }),
                format: AutoFormat::Json,
                pilot_lines: 0,
                pilot_hits: 0,
                rows_matched: 0,
            });
        }
        if hdr.is_leading_jsonc() || hdr.is_stream_vault() || self.pred_masks.is_empty() {
            return if CHECK_UTF8 {
                self.execute_bytes(bytes, on_batch)
            } else {
                // SAFETY: caller entered via `execute_with_router(&str)`.
                let s = unsafe { core::str::from_utf8_unchecked(bytes) };
                self.execute(s, on_batch)
            };
        }

        let n_tesla = self.pred_masks.len();
        let expected_arms = n_tesla + 1;
        let arm = if router.num_arms() == expected_arms {
            router.select_arm(None)
        } else {
            n_tesla
        };
        let (route, mask_opt) = if arm < n_tesla {
            let (pidx, ref m) = self.pred_masks[arm];
            (
                EngineRoute::TeslaDiode {
                    predicate_idx: pidx,
                },
                Some(m),
            )
        } else {
            (EngineRoute::VenturiLaminar, None)
        };

        let mut total_rows_seen = 0usize;
        let res =
            self.run_seq_route::<CHECK_UTF8>(bytes, route, mask_opt, 0, 0, false, &mut |b, sel| {
                total_rows_seen += b.len();
                on_batch(b, sel);
            });
        match res {
            Ok(st) => {
                if router.num_arms() == expected_arms {
                    // Estimate true stream selectivity `sel_ratio` and reward the arm that matches
                    // `self.bypass_threshold`!
                    let est_total_lines = (bytes.len() / 64).max(total_rows_seen).max(1);
                    let sel_ratio = if arm < n_tesla {
                        // In TeslaDiode, `total_rows_seen` is the number of prefilter survivor lines!
                        (total_rows_seen as f64 / est_total_lines as f64).clamp(0.0, 1.0)
                    } else {
                        (st.rows_matched as f64 / total_rows_seen.max(1) as f64).clamp(0.0, 1.0)
                    };
                    let thresh = self.bypass_threshold.clamp(0.02, 0.80);
                    let (reward, cost) = if arm < n_tesla {
                        // TeslaDiode shines when `sel_ratio <= thresh` and pays copy+double-scan penalty when dense!
                        let r = if sel_ratio <= thresh {
                            1.0 - 0.5 * (sel_ratio / thresh)
                        } else {
                            (0.35 * (1.0 - sel_ratio)).max(0.05)
                        };
                        (r, 0.12 + 1.40 * sel_ratio)
                    } else {
                        // VenturiLaminar shines when `sel_ratio > thresh`!
                        let r = if sel_ratio > thresh {
                            0.85 + 0.15 * sel_ratio
                        } else {
                            0.30 + 0.25 * (sel_ratio / thresh)
                        };
                        (r, 1.0)
                    };
                    router.update(arm, reward, cost);
                }
                Ok(st)
            }
            Err(e) if !is_jsonc_candidate(bytes) => Err(e),
            Err(_) => {
                if CHECK_UTF8 {
                    self.execute_bytes(bytes, on_batch)
                } else {
                    let s = unsafe { core::str::from_utf8_unchecked(bytes) };
                    self.execute(s, on_batch)
                }
            }
        }
    }

    /// Execute the adaptive query sequentially on raw UTF-8 `&[u8]`, rejecting non-matching
    /// documents via single-pass fused Tesla before Rule 0 (`is_jsonc_candidate` / `to_vec` /
    /// `strip_jsonc_in_place` / Stage-1) whenever sound, and falling back to JSONC normalization
    /// automatically when comments or trailing commas exist.
    pub fn execute_bytes<F: FnMut(&ColumnBatch, &SelectionMask)>(
        &self,
        bytes: &[u8],
        mut on_batch: F,
    ) -> Result<AdaptiveStats, JsonParseError> {
        let hdr = probe_header(bytes);
        if hdr.is_empty() || self.plan.is_empty() {
            let _ = crate::utf8::validate_utf8_str(bytes)?;
            return Ok(AdaptiveStats::default());
        }
        if let Some(predicate_idx) = self.try_doc_reject(bytes) {
            return Ok(AdaptiveStats {
                route: Some(EngineRoute::TeslaDocReject { predicate_idx }),
                format: AutoFormat::Json,
                pilot_lines: 0,
                pilot_hits: 0,
                rows_matched: 0,
            });
        }
        if !hdr.is_leading_jsonc() {
            match self.execute_seq_core::<true>(bytes, hdr, false, &mut on_batch) {
                Ok(st) => return Ok(st),
                Err(e) if !is_jsonc_candidate(bytes) => return Err(e),
                Err(_) => {}
            }
        }
        if let Some((route, mask, pilot_lines, pilot_hits)) = self.try_late_strip_jsonc_route(bytes)
        {
            return self.run_seq_route::<true>(
                bytes,
                route,
                Some(mask),
                pilot_lines,
                pilot_hits,
                true,
                &mut on_batch,
            );
        }
        let _ = crate::utf8::validate_utf8_str(bytes)?;
        let mut owned = bytes.to_vec();
        strip_jsonc_in_place(&mut owned)?;
        let owned_hdr = probe_header(&owned);
        let mut st = self.execute_seq_core::<false>(&owned, owned_hdr, false, &mut on_batch)?;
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
        hdr: HeaderFlags,
        strip_survivors: bool,
        on_batch: &F,
    ) -> Result<(Vec<T>, AdaptiveStats), JsonParseError> {
        if hdr.is_empty() || self.plan.is_empty() {
            if CHECK_UTF8 {
                let _ = crate::utf8::validate_utf8_str(bytes)?;
            }
            return Ok((Vec::new(), AdaptiveStats::default()));
        }
        let (route, mask_opt, pilot_lines, pilot_hits) =
            self.classify_route_with_header(bytes, hdr);
        self.run_par_route::<CHECK_UTF8, T, F>(
            bytes,
            route,
            mask_opt,
            pilot_lines,
            pilot_hits,
            strip_survivors,
            on_batch,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_par_route<
        const CHECK_UTF8: bool,
        T: Send,
        F: Fn(&ColumnBatch, &SelectionMask) -> T + Sync,
    >(
        &self,
        bytes: &[u8],
        route: EngineRoute,
        mask_opt: Option<&JsonMask>,
        pilot_lines: usize,
        pilot_hits: usize,
        strip_survivors: bool,
        on_batch: &F,
    ) -> Result<(Vec<T>, AdaptiveStats), JsonParseError> {
        if matches!(route, EngineRoute::StreamVault)
            || bytes.len() < PAR_MIN_BYTES
            || crate::pool::effective_threads() <= 1
        {
            let mut results = Vec::new();
            let stats = self.run_seq_route::<CHECK_UTF8>(
                bytes,
                route,
                mask_opt,
                pilot_lines,
                pilot_hits,
                strip_survivors,
                &mut |b, sel| {
                    results.push(on_batch(b, sel));
                },
            )?;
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
                let mask = mask_opt.unwrap();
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
                        let mut surv_rows = 0usize;
                        let mut local = Vec::new();
                        let mut matched_here = 0usize;
                        let mut err_out: Option<JsonParseError> = None;
                        let mut initialized = false;
                        mask.for_each_matching_line(chunk, |raw_line, _| {
                            if err_out.is_some() {
                                return;
                            }
                            let (sc, batch, sel, survivors) = tls.get_or_insert_with(|| {
                                (
                                    ParserScratch::for_tokens(16 * 1024),
                                    ColumnBatch::with_capacity(self.plan, batch_rows),
                                    SelectionMask::default(),
                                    Vec::with_capacity(8192),
                                )
                            });
                            if !initialized {
                                batch.reconfigure(self.plan, batch_rows);
                                survivors.clear();
                                initialized = true;
                            }
                            let line = if strip_survivors
                                && raw_line.len() >= 3
                                && raw_line[0] == 0xEF
                                && raw_line[1] == 0xBB
                                && raw_line[2] == 0xBF
                            {
                                &raw_line[3..]
                            } else {
                                raw_line
                            };
                            survivors.extend_from_slice(line);
                            survivors.push(b'\n');
                            surv_rows += 1;
                            if surv_rows >= batch_rows
                                && let Err(e) = flush_survivors_batch(
                                    strip_survivors,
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
                        if initialized {
                            let (sc, batch, sel, survivors) = tls.as_mut().unwrap();
                            flush_survivors_batch(
                                strip_survivors,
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
                        }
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
                        format: if strip_survivors {
                            AutoFormat::Jsonc
                        } else {
                            AutoFormat::Json
                        },
                        pilot_lines,
                        pilot_hits,
                        rows_matched: total_matched.load(Ordering::Relaxed),
                    },
                ))
            }
            EngineRoute::StreamVault | EngineRoute::TeslaDocReject { .. } => unreachable!(),
        }
    }

    /// Execute the adaptive query in parallel across cores over raw UTF-8 `&[u8]`, preserving
    /// document chunk order, rejecting non-matching documents before Rule 0 whenever sound, and
    /// falling back to JSONC normalization automatically when comments or trailing commas are present.
    pub fn execute_par_bytes<T: Send, F: Fn(&ColumnBatch, &SelectionMask) -> T + Sync>(
        &self,
        bytes: &[u8],
        on_batch: F,
    ) -> Result<(Vec<T>, AdaptiveStats), JsonParseError> {
        let hdr = probe_header(bytes);
        if hdr.is_empty() || self.plan.is_empty() {
            let _ = crate::utf8::validate_utf8_str(bytes)?;
            return Ok((Vec::new(), AdaptiveStats::default()));
        }
        let is_small_or_seq = bytes.len() < PAR_MIN_BYTES || crate::pool::effective_threads() <= 1;
        if is_small_or_seq {
            if let Some(predicate_idx) = self.try_doc_reject(bytes) {
                return Ok((
                    Vec::new(),
                    AdaptiveStats {
                        route: Some(EngineRoute::TeslaDocReject { predicate_idx }),
                        format: AutoFormat::Json,
                        pilot_lines: 0,
                        pilot_hits: 0,
                        rows_matched: 0,
                    },
                ));
            }
        } else if (hdr.is_leading_jsonc() || hdr.is_stream_vault())
            && let Some(predicate_idx) = self.try_doc_reject_par(bytes)
        {
            return Ok((
                Vec::new(),
                AdaptiveStats {
                    route: Some(EngineRoute::TeslaDocReject { predicate_idx }),
                    format: AutoFormat::Json,
                    pilot_lines: 0,
                    pilot_hits: 0,
                    rows_matched: 0,
                },
            ));
        }
        if !hdr.is_leading_jsonc() {
            match self.execute_par_core::<true, T, F>(bytes, hdr, false, &on_batch) {
                Ok(out) => return Ok(out),
                Err(e) if !is_jsonc_candidate(bytes) => return Err(e),
                Err(_) => {}
            }
            if !is_small_or_seq && let Some(predicate_idx) = self.try_doc_reject_par(bytes) {
                return Ok((
                    Vec::new(),
                    AdaptiveStats {
                        route: Some(EngineRoute::TeslaDocReject { predicate_idx }),
                        format: AutoFormat::Json,
                        pilot_lines: 0,
                        pilot_hits: 0,
                        rows_matched: 0,
                    },
                ));
            }
        }
        if let Some((route, mask, pilot_lines, pilot_hits)) = self.try_late_strip_jsonc_route(bytes)
        {
            return self.run_par_route::<true, T, F>(
                bytes,
                route,
                Some(mask),
                pilot_lines,
                pilot_hits,
                true,
                &on_batch,
            );
        }
        let _ = crate::utf8::validate_utf8_str(bytes)?;
        let mut owned = bytes.to_vec();
        strip_jsonc_in_place(&mut owned)?;
        let owned_hdr = probe_header(&owned);
        let (out, mut st) =
            self.execute_par_core::<false, T, F>(&owned, owned_hdr, false, &on_batch)?;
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

        let mut invalid_diode = String::new();
        for i in 0..32u64 {
            let st = if i == 31 { "error" } else { "ok" };
            let _ = writeln!(invalid_diode, "{{\"id\":{i},\"status\":\"{st}\"}}");
        }
        let mut invalid_diode_bytes = invalid_diode.into_bytes();
        invalid_diode_bytes.extend_from_slice(b"{\"id\":99,\"status\":\"ok\",\"x\":\"\xFF\"}\n");
        assert!(
            AdaptiveQuery::new(&plan_sel)
                .where_str_eq("/status", "error")
                .execute_bytes(&invalid_diode_bytes, |_, _| {})
                .is_err()
        );
        assert!(
            AdaptiveQuery::new(&plan_sel)
                .where_str_eq("/status", "ok")
                .execute_bytes(b"{\"id\":1,\"status\":\"ok\",\"x\":\"\x80\"}\n", |_, _| {})
                .is_err()
        );
    }

    #[test]
    fn adaptive_tesla_doc_reject_pre_rule0_and_soundness() {
        use crate::tesla::{AndMask, is_doc_prefilter_literal};

        let plan = ProjectionPlan::compile(&[
            ColSpec {
                pointer: "/id",
                kind: ColKind::U64,
            },
            ColSpec {
                pointer: "/status",
                kind: ColKind::DictStr,
            },
            ColSpec {
                pointer: "/msg",
                kind: ColKind::RawStr,
            },
        ])
        .unwrap();

        let malformed_jsonc = b"// leading comment\n/* unterminated block comment\n{\n  \"id\": 1,\n  \"status\": \"ok\",\n  broken_syntax: ???\n";
        let q_err = AdaptiveQuery::new(&plan).where_str_eq("/status", "error");
        assert!(q_err.can_reject_document(malformed_jsonc));

        let mut hits = 0usize;
        let st_str = q_err
            .execute(core::str::from_utf8(malformed_jsonc).unwrap(), |_, _| {
                hits += 1;
            })
            .expect("malformed JSONC without match must be rejected before strip/parse");
        assert_eq!(
            st_str.route,
            Some(EngineRoute::TeslaDocReject { predicate_idx: 0 })
        );
        assert_eq!(st_str.rows_matched, 0);
        assert_eq!(hits, 0);

        let st_bytes = q_err
            .execute_bytes(malformed_jsonc, |_, _| hits += 1)
            .expect("execute_bytes must reject malformed JSONC without match");
        assert_eq!(
            st_bytes.route,
            Some(EngineRoute::TeslaDocReject { predicate_idx: 0 })
        );
        assert_eq!(st_bytes.rows_matched, 0);

        let (par_out, st_par) = q_err
            .execute_par_bytes(malformed_jsonc, |_, sel| sel.count_ones())
            .expect("execute_par_bytes must reject malformed JSONC without match");
        assert!(par_out.is_empty());
        assert_eq!(
            st_par.route,
            Some(EngineRoute::TeslaDocReject { predicate_idx: 0 })
        );

        let mono_arr =
            br#"[{"id":1,"status":"ok","msg":"fine"},{"id":2,"status":"warn","msg":"ok"}]"#;
        let st_mono = q_err.execute_bytes(mono_arr, |_, _| hits += 1).unwrap();
        assert_eq!(
            st_mono.route,
            Some(EngineRoute::TeslaDocReject { predicate_idx: 0 })
        );
        assert_eq!(hits, 0);

        let escaped_jsonc = br#"// JSONC config with escaped value
[
  { "id": 42, "status": "err\u006fr", "msg": "disk", },
  { "id": 43, "status": "ok", "msg": "fine", },
]
"#;
        assert!(!q_err.can_reject_document(escaped_jsonc));
        let mut found_ids = Vec::new();
        let st_esc = q_err
            .execute_bytes(escaped_jsonc, |b, sel| {
                b.collect_u64(0, sel, &mut found_ids);
            })
            .unwrap();
        assert_eq!(st_esc.format, AutoFormat::Jsonc);
        assert_eq!(st_esc.route, Some(EngineRoute::StreamVault));
        assert_eq!(found_ids, vec![42]);

        for bad in [
            b"a,b".as_slice(),
            b"a{b",
            b"a}b",
            b"a[b",
            b"a]b",
            b"a:b",
            b"a\"b",
            b"a/b",
            b"a=b",
            b"a\\b",
            b"hello world",
            b"line\nbreak",
        ] {
            assert!(!is_doc_prefilter_literal(bad), "should reject {:?}", bad);
            let m = JsonMask::literal(bad).unwrap();
            assert!(!m.is_doc_prefilter_eligible());
            assert!(!m.can_reject_document_before_strip(b"{}"));
        }
        assert!(is_doc_prefilter_literal(b"nvme0_timeout"));
        let q_ineligible = AdaptiveQuery::new(&plan).where_str_contains("/msg", "a/b");
        assert!(!q_ineligible.can_reject_document(malformed_jsonc));
        assert!(
            q_ineligible
                .execute_bytes(malformed_jsonc, |_, _| {})
                .is_err(),
            "ineligible literal must NOT skip strip/parse"
        );

        let m_ok = JsonMask::any_literal(&[b"nvme0", b"timeout"]).unwrap();
        assert!(m_ok.is_doc_prefilter_eligible());
        assert!(m_ok.can_reject_document_before_strip(malformed_jsonc));
        assert!(!m_ok.can_reject_document_before_strip(escaped_jsonc));
        assert!(!m_ok.can_reject_document_before_strip(b"{\"msg\":\"nvme0\"}"));

        let and_m = AndMask::from_masks(vec![
            JsonMask::literal(b"ok").unwrap(),
            JsonMask::literal(b"nvme0").unwrap(),
        ])
        .unwrap();
        assert!(and_m.can_reject_document_before_strip(mono_arr));
        assert!(!and_m.can_reject_document_before_strip(escaped_jsonc));

        let mut jc_nd = String::from("\u{feff}// NDJSON JSONC header (no block comments)\n");
        jc_nd.push_str("// comment mentioning \"error\" must NOT produce a false positive\n");
        let mut exp_jc_ids = Vec::new();
        for i in 0..300u64 {
            let st = if i % 60 == 7 {
                exp_jc_ids.push(i);
                "error"
            } else {
                "ok"
            };
            let _ = writeln!(
                jc_nd,
                "{{\"id\":{i},\"status\":\"{st}\",\"msg\":\"tick\",}} // inline comment {i}"
            );
        }
        let mut got_jc_ids = Vec::new();
        let st_late = q_err
            .execute_bytes(jc_nd.as_bytes(), |b, sel| {
                b.collect_u64(0, sel, &mut got_jc_ids);
            })
            .unwrap();
        assert_eq!(st_late.format, AutoFormat::Jsonc);
        assert_eq!(
            st_late.route,
            Some(EngineRoute::TeslaDiode { predicate_idx: 0 })
        );
        assert_eq!(got_jc_ids, exp_jc_ids);

        // Online KantorovichUcb1Router regime-shift adaptation (sparse -> dense -> sparse, 0 pilot lines!)
        let mut router = q_err.new_router();
        let mut sparse_chunk = String::new();
        for i in 0..200u64 {
            let st = if i == 99 { "error" } else { "ok" };
            let _ = writeln!(
                sparse_chunk,
                "{{\"id\":{i},\"status\":\"{st}\",\"msg\":\"x\"}}"
            );
        }
        let mut dense_chunk = String::new();
        for i in 0..200u64 {
            let st = if i % 5 == 0 { "ok" } else { "error" };
            let _ = writeln!(
                dense_chunk,
                "{{\"id\":{i},\"status\":\"{st}\",\"msg\":\"x\"}}"
            );
        }
        let mut last_sparse_route = None;
        for _ in 0..10 {
            let mut cnt = 0usize;
            let st = q_err
                .execute_with_router(&sparse_chunk, &mut router, |_, sel| cnt += sel.count_ones())
                .unwrap();
            assert_eq!(cnt, 1);
            assert_eq!(st.pilot_lines, 0);
            last_sparse_route = st.route;
        }
        assert_eq!(
            last_sparse_route,
            Some(EngineRoute::TeslaDiode { predicate_idx: 0 })
        );

        let mut last_dense_route = None;
        for _ in 0..16 {
            let mut cnt = 0usize;
            let st = q_err
                .execute_with_router(&dense_chunk, &mut router, |_, sel| cnt += sel.count_ones())
                .unwrap();
            assert_eq!(cnt, 160);
            assert_eq!(st.pilot_lines, 0);
            last_dense_route = st.route;
        }
        assert_eq!(last_dense_route, Some(EngineRoute::VenturiLaminar));
    }
}
