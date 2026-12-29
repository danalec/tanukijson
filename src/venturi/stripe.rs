// SPDX-License-Identifier: AGPL-3.0-only

//! Tier 2 (Storage Tier) Shredded Stripes, Typed Zone Maps (`bloom512` + `sig512`),
//! Lossless `_residual`, batched `LazyOndemand` auto-shredding, integer dictionary / FOR /
//! Delta / RLE encodings, and `.tvs` / `catalog.tvc` v2 (+ v1 compat) serialization.
use super::batch::{ColumnBatch, ColumnData, DictCodes, intern_dict};
use super::plan::{ColKind, ProjectionPlan, push_escaped_pointer_segment};
use crate::index_parser::ParserScratch;
use crate::ondemand::{LazyOndemand, LazyValue};
use crate::parser::JsonParseError;
use crate::tesla::ngram::{JsonSig512, build_sig512};
use crate::tesla::pack::crc32_ieee;
use crate::token_ondemand::{TokenValue, for_each_ndjson_token_batch};
use crate::value::{Number, write_escaped};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::string::String;
use std::vec::Vec;

pub const STRIPE_MAGIC_V1: &[u8; 8] = b"TNKVS001";
pub const STRIPE_MAGIC: &[u8; 8] = b"TNKVS002";
pub const CATALOG_MAGIC_V1: &[u8; 8] = b"TNKVC001";
pub const CATALOG_MAGIC: &[u8; 8] = b"TNKVC002";
pub const FORMAT_VERSION_V1: u32 = 1;
pub const FORMAT_VERSION: u32 = 2;
pub const DEFAULT_STRIPE_ROWS: usize = 16_384;
pub(crate) const MAX_STRIPE_ROWS: usize = 16 * 1024 * 1024;

pub const DICT_WIDTH_1BIT: u8 = 129;
pub const DICT_WIDTH_2BIT: u8 = 130;
pub const DICT_WIDTH_4BIT: u8 = 132;

pub const ENC_RAW: u8 = 0;
pub const ENC_FOR_PACKED: u8 = 1;
pub const ENC_DELTA_PACKED: u8 = 2;
pub const ENC_RLE: u8 = 3;
pub const ENC_INT_DICT: u8 = 4;

/// Configuration for automatic JSON shredding into typed stripe columns + `_residual`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShredConfig {
    pub max_columns: usize,
    pub min_freq_pct: u8,
    pub dict_cardinality_limit: usize,
    pub build_raw_sig512: bool,
    pub max_shred_depth: u8,
}

impl Default for ShredConfig {
    fn default() -> Self {
        Self {
            max_columns: 64,
            min_freq_pct: 5,
            dict_cardinality_limit: 256,
            build_raw_sig512: true,
            max_shred_depth: 2,
        }
    }
}

#[inline(always)]
fn bloom512_hashes(v: u64) -> (u64, u64) {
    let mut h1 = v.wrapping_mul(0x517c_c1b7_2722_0a95);
    h1 ^= h1 >> 32;
    let h2 = v.rotate_left(17).wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (h1, h2)
}

#[inline(always)]
pub(crate) fn bloom512_insert(bf: &mut [u64; 8], v: u64) {
    if (bf[0] & bf[1] & bf[2] & bf[3] & bf[4] & bf[5] & bf[6] & bf[7]) == u64::MAX {
        return;
    }
    let (h1, h2) = bloom512_hashes(v);
    for k in 0..4u64 {
        let bit = (h1.wrapping_add(k.wrapping_mul(h2)) & 511) as usize;
        bf[bit >> 6] |= 1u64 << (bit & 63);
    }
}

#[inline(always)]
pub(crate) fn bloom512_may_contain(bf: &[u64; 8], v: u64) -> bool {
    let (h1, h2) = bloom512_hashes(v);
    for k in 0..4u64 {
        let bit = (h1.wrapping_add(k.wrapping_mul(h2)) & 511) as usize;
        if ((bf[bit >> 6] >> (bit & 63)) & 1) == 0 {
            return false;
        }
    }
    true
}

/// Typed per-stripe pruning metadata.
#[derive(Clone, Debug, PartialEq)]
pub enum ZoneMap {
    U64 {
        min: u64,
        max: u64,
        null_count: u32,
        sum_hint: u128,
        bloom512: Option<[u64; 8]>,
    },
    I64 {
        min: i64,
        max: i64,
        null_count: u32,
        sum_hint: i128,
        bloom512: Option<[u64; 8]>,
    },
    F64 {
        min: f64,
        max: f64,
        null_count: u32,
        has_nan: bool,
        sum_hint: Option<f64>,
    },
    Bool {
        true_count: u32,
        false_count: u32,
        null_count: u32,
    },
    DictStr {
        dict: Vec<String>,
        present_mask: Vec<u64>,
        null_count: u32,
        sig512: Option<JsonSig512>,
    },
    RawStr {
        min_len: u32,
        max_len: u32,
        null_count: u32,
        sig512: Option<JsonSig512>,
    },
}

impl ZoneMap {
    pub fn kind(&self) -> ColKind {
        match self {
            Self::U64 { .. } => ColKind::U64,
            Self::I64 { .. } => ColKind::I64,
            Self::F64 { .. } => ColKind::F64,
            Self::Bool { .. } => ColKind::Bool,
            Self::DictStr { .. } => ColKind::DictStr,
            Self::RawStr { .. } => ColKind::RawStr,
        }
    }

    pub fn null_count(&self) -> u32 {
        match *self {
            Self::U64 { null_count, .. }
            | Self::I64 { null_count, .. }
            | Self::F64 { null_count, .. }
            | Self::Bool { null_count, .. }
            | Self::DictStr { null_count, .. }
            | Self::RawStr { null_count, .. } => null_count,
        }
    }

    #[inline]
    #[allow(clippy::type_complexity)]
    fn int_bounds(&self, row_count: u32) -> Result<Option<(i128, i128, Option<&[u64; 8]>)>, ()> {
        match self {
            Self::U64 {
                min,
                max,
                null_count,
                bloom512,
                ..
            } => Ok((*null_count < row_count).then_some((
                i128::from(*min),
                i128::from(*max),
                bloom512.as_ref(),
            ))),
            Self::I64 {
                min,
                max,
                null_count,
                bloom512,
                ..
            } => Ok((*null_count < row_count).then_some((
                i128::from(*min),
                i128::from(*max),
                bloom512.as_ref(),
            ))),
            _ => Err(()),
        }
    }
    #[inline]
    fn int_check(
        &self,
        row_count: u32,
        pred: impl FnOnce(i128, i128, Option<&[u64; 8]>) -> bool,
    ) -> bool {
        self.int_bounds(row_count)
            .map_or(true, |b| b.is_some_and(|(lo, hi, bf)| pred(lo, hi, bf)))
    }
    pub fn may_satisfy_u64_gt(&self, t: u64, rc: u32) -> bool {
        self.int_check(rc, |_, hi, _| hi > i128::from(t))
    }
    pub fn may_satisfy_u64_eq(&self, t: u64, rc: u32) -> bool {
        self.int_check(rc, |lo, hi, bf| {
            (lo..=hi).contains(&i128::from(t)) && bf.is_none_or(|f| bloom512_may_contain(f, t))
        })
    }
    pub fn may_satisfy_u64_between(&self, lo: u64, hi: u64, rc: u32) -> bool {
        self.int_check(rc, |zlo, zhi, _| {
            zhi >= i128::from(lo) && zlo <= i128::from(hi)
        })
    }
    pub fn may_satisfy_i64_gt(&self, t: i64, rc: u32) -> bool {
        self.int_check(rc, |_, hi, _| hi > i128::from(t))
    }
    pub fn may_satisfy_i64_ge(&self, t: i64, rc: u32) -> bool {
        self.int_check(rc, |_, hi, _| hi >= i128::from(t))
    }
    pub fn may_satisfy_i64_lt(&self, t: i64, rc: u32) -> bool {
        self.int_check(rc, |lo, _, _| lo < i128::from(t))
    }
    pub fn may_satisfy_i64_eq(&self, t: i64, rc: u32) -> bool {
        self.int_check(rc, |lo, hi, bf| {
            (lo..=hi).contains(&i128::from(t))
                && bf.is_none_or(|f| bloom512_may_contain(f, t as u64))
        })
    }
    pub fn may_satisfy_i64_ne(&self, t: i64, rc: u32) -> bool {
        self.int_check(rc, |lo, hi, _| {
            !(lo == i128::from(t) && hi == i128::from(t))
        })
    }
    pub fn may_satisfy_i64_between(&self, lo: i64, hi: i64, rc: u32) -> bool {
        self.int_check(rc, |zlo, zhi, _| {
            zhi >= i128::from(lo) && zlo <= i128::from(hi)
        })
    }
    pub fn may_satisfy_f64_gt(&self, t: f64, rc: u32) -> bool {
        !matches!(*self, Self::F64 { max, null_count, .. } if !(null_count < rc && max > t))
    }
    pub fn may_satisfy_f64_lt(&self, t: f64, rc: u32) -> bool {
        !matches!(*self, Self::F64 { min, null_count, .. } if !(null_count < rc && min < t))
    }
    pub fn may_satisfy_bool_eq(&self, exp: bool) -> bool {
        !matches!(*self, Self::Bool { true_count, false_count, .. } if (if exp { true_count } else { false_count }) == 0)
    }
    pub fn may_satisfy_dict_eq(&self, needle: &str) -> bool {
        match self {
            Self::DictStr {
                dict, present_mask, ..
            } => dict
                .iter()
                .position(|d| d == needle)
                .is_some_and(|i| ((present_mask[i >> 6] >> (i & 63)) & 1) != 0),
            _ => true,
        }
    }
    pub fn may_satisfy_dict_ne(&self, needle: &str, row_count: u32) -> bool {
        match self {
            Self::DictStr {
                dict,
                present_mask,
                null_count,
                ..
            } => {
                *null_count < row_count
                    && dict
                        .iter()
                        .enumerate()
                        .any(|(i, d)| d != needle && ((present_mask[i >> 6] >> (i & 63)) & 1) != 0)
            }
            _ => true,
        }
    }
    pub fn may_satisfy_raw_sigs(&self, queries: &[JsonSig512], row_count: u32) -> bool {
        match self {
            Self::RawStr {
                null_count, sig512, ..
            } => {
                *null_count < row_count
                    && sig512
                        .as_ref()
                        .is_none_or(|s| queries.is_empty() || s.contains_any_query(queries))
            }
            Self::DictStr {
                dict,
                present_mask,
                null_count,
                sig512,
            } => {
                if *null_count >= row_count {
                    return false;
                }
                if queries.is_empty() {
                    return true;
                }
                if let Some(sig) = sig512 {
                    return sig.contains_any_query(queries);
                }
                dict.iter().enumerate().any(|(i, s)| {
                    ((present_mask[i >> 6] >> (i & 63)) & 1) != 0
                        && build_sig512(s.as_bytes()).contains_any_query(queries)
                })
            }
            _ => true,
        }
    }

    // --- 3-Valued Kleene Dual-Rail `(may_true, may_false)` ZoneMap Summaries ---

    #[inline]
    pub fn kleene_u64_eq(&self, t: u64, rc: u32) -> crate::bitmask_tape::KleeneBool {
        crate::bitmask_tape::KleeneBool {
            may_true: self.may_satisfy_u64_eq(t, rc),
            may_false: self.null_count() > 0
                || self.int_check(rc, |lo, hi, _| {
                    !(lo == i128::from(t) && hi == i128::from(t))
                }),
        }
    }

    #[inline]
    pub fn kleene_u64_gt(&self, t: u64, rc: u32) -> crate::bitmask_tape::KleeneBool {
        crate::bitmask_tape::KleeneBool {
            may_true: self.may_satisfy_u64_gt(t, rc),
            may_false: self.null_count() > 0 || self.int_check(rc, |lo, _, _| lo <= i128::from(t)),
        }
    }

    #[inline]
    pub fn kleene_u64_between(&self, lo: u64, hi: u64, rc: u32) -> crate::bitmask_tape::KleeneBool {
        crate::bitmask_tape::KleeneBool {
            may_true: self.may_satisfy_u64_between(lo, hi, rc),
            may_false: self.null_count() > 0
                || self.int_check(rc, |zlo, zhi, _| {
                    zlo < i128::from(lo) || zhi > i128::from(hi)
                }),
        }
    }

    #[inline]
    pub fn kleene_i64_eq(&self, t: i64, rc: u32) -> crate::bitmask_tape::KleeneBool {
        crate::bitmask_tape::KleeneBool {
            may_true: self.may_satisfy_i64_eq(t, rc),
            may_false: self.null_count() > 0 || self.may_satisfy_i64_ne(t, rc),
        }
    }

    #[inline]
    pub fn kleene_i64_gt(&self, t: i64, rc: u32) -> crate::bitmask_tape::KleeneBool {
        crate::bitmask_tape::KleeneBool {
            may_true: self.may_satisfy_i64_gt(t, rc),
            may_false: self.null_count() > 0 || self.int_check(rc, |lo, _, _| lo <= i128::from(t)),
        }
    }

    #[inline]
    pub fn kleene_i64_lt(&self, t: i64, rc: u32) -> crate::bitmask_tape::KleeneBool {
        crate::bitmask_tape::KleeneBool {
            may_true: self.may_satisfy_i64_lt(t, rc),
            may_false: self.null_count() > 0 || self.may_satisfy_i64_ge(t, rc),
        }
    }

    #[inline]
    pub fn kleene_i64_between(&self, lo: i64, hi: i64, rc: u32) -> crate::bitmask_tape::KleeneBool {
        crate::bitmask_tape::KleeneBool {
            may_true: self.may_satisfy_i64_between(lo, hi, rc),
            may_false: self.null_count() > 0
                || self.int_check(rc, |zlo, zhi, _| {
                    zlo < i128::from(lo) || zhi > i128::from(hi)
                }),
        }
    }

    #[inline]
    pub fn kleene_f64_gt(&self, t: f64, rc: u32) -> crate::bitmask_tape::KleeneBool {
        let mf = match *self {
            Self::F64 {
                min,
                null_count,
                has_nan,
                ..
            } => null_count > 0 || has_nan || min.is_nan() || min <= t,
            _ => true,
        };
        crate::bitmask_tape::KleeneBool {
            may_true: self.may_satisfy_f64_gt(t, rc),
            may_false: mf,
        }
    }

    #[inline]
    pub fn kleene_bool_eq(&self, exp: bool) -> crate::bitmask_tape::KleeneBool {
        crate::bitmask_tape::KleeneBool {
            may_true: self.may_satisfy_bool_eq(exp),
            may_false: self.null_count() > 0 || self.may_satisfy_bool_eq(!exp),
        }
    }

    #[inline]
    pub fn kleene_dict_eq(&self, needle: &str, row_count: u32) -> crate::bitmask_tape::KleeneBool {
        crate::bitmask_tape::KleeneBool {
            may_true: self.may_satisfy_dict_eq(needle),
            may_false: self.null_count() > 0 || self.may_satisfy_dict_ne(needle, row_count),
        }
    }

    #[inline]
    pub fn kleene_raw_sigs(
        &self,
        queries: &[JsonSig512],
        row_count: u32,
    ) -> crate::bitmask_tape::KleeneBool {
        crate::bitmask_tape::KleeneBool::bloom(self.may_satisfy_raw_sigs(queries, row_count))
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ColumnDescriptor {
    pub pointer: String,
    pub kind: ColKind,
    pub data_offset: u64,
    pub data_len: u64,
    pub data_crc32: u32,
    pub validity_offset: u64,
    pub validity_len: u64,
    pub dict_width: u8,
    pub encoding_tag: u8,
    pub zone_map: ZoneMap,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ResidualDescriptor {
    pub data_offset: u64,
    pub data_len: u64,
    pub data_crc32: u32,
    pub non_empty_count: u32,
    pub sig512: Option<JsonSig512>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct StripeFooter {
    pub stripe_id: u32,
    pub row_count: u32,
    pub raw_bytes: u64,
    pub columns: Vec<ColumnDescriptor>,
    pub residual: ResidualDescriptor,
}

#[derive(Clone, Debug, PartialEq)]
pub struct StripeCatalogEntry {
    pub stripe_id: u32,
    pub filename: String,
    pub row_count: u32,
    pub raw_bytes: u64,
    pub raw_offset: u64,
    pub raw_len: u64,
    pub columns: Vec<ColumnDescriptor>,
    pub residual: Option<ResidualDescriptor>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct StripeCatalog {
    pub stripes: Vec<StripeCatalogEntry>,
}

impl StripeCatalog {
    /// Soundly evaluate a compiled [`crate::bitmask_tape::BitmaskPredicateTape`] across `ZoneMap`
    /// stripe summaries using 3-valued Kleene dual-rail logic (`(may_true, may_false)`), returning
    /// a packed `u64` survivor bitmask (`1` bit per stripe in `self.stripes`) with **0 false
    /// negatives** across arbitrary nested `NOT`, `AND`, `OR`, `XOR`, and `ITE/MUX`.
    ///
    /// When `constraints` prove `tape` unsatisfiable (`PROVEN UNSAT`), short-circuits immediately
    /// to an all-zero mask without invoking `atom_eval` on any stripe.
    pub fn eval_zone_map_kleene_tape(
        &self,
        tape: &crate::bitmask_tape::BitmaskPredicateTape,
        constraints: Option<&crate::bitmask_tape::PredicateConstraints<'_>>,
        mut atom_eval: impl FnMut(u32, &StripeCatalogEntry) -> crate::bitmask_tape::KleeneBool,
    ) -> Vec<u64> {
        let n_stripes = self.stripes.len();
        let n_words = n_stripes.div_ceil(64);
        let mut out = vec![0u64; n_words];
        if n_stripes == 0 {
            return out;
        }
        let default_c = crate::bitmask_tape::PredicateConstraints::default();
        if tape.is_unsat_with_constraints(constraints.unwrap_or(&default_c)) {
            return out;
        }
        if let Some(k) = tape.out.is_const() {
            if k {
                out.fill(u64::MAX);
                let rem = n_stripes & 63;
                if rem != 0 {
                    *out.last_mut().unwrap() &= (1u64 << rem) - 1;
                }
            }
            return out;
        }

        let n_vars = tape.vars as usize;
        let need = tape.total_regs().max(1);
        let mut mt_512 = vec![[0u64; 8]; n_vars];
        let mut mf_512 = vec![[0u64; 8]; n_vars];
        let mut rmt_512 = vec![[0u64; 8]; need];
        let mut rmf_512 = vec![[0u64; 8]; need];
        let mut in_64 = vec![crate::bitmask_tape::KleeneMask64::default(); n_vars];
        let mut regs_64 = vec![crate::bitmask_tape::KleeneMask64::default(); need];

        let mut w = 0usize;
        while w + 8 <= n_words {
            for a in 0..n_vars {
                mt_512[a] = [0u64; 8];
                mf_512[a] = [0u64; 8];
                for sub in 0..8 {
                    let base = (w + sub) * 64;
                    let (mut mt, mut mf) = (0u64, 0u64);
                    for b in 0..64 {
                        let kb = atom_eval(a as u32, &self.stripes[base + b]);
                        if kb.may_true {
                            mt |= 1u64 << b;
                        }
                        if kb.may_false {
                            mf |= 1u64 << b;
                        }
                    }
                    mt_512[a][sub] = mt;
                    mf_512[a][sub] = mf;
                }
            }
            let (res_mt, _) =
                tape.eval_kleene_u64x8_with_scratch(&mt_512, &mf_512, &mut rmt_512, &mut rmf_512);
            out[w..w + 8].copy_from_slice(&res_mt);
            w += 8;
        }
        while w < n_words {
            let base = w * 64;
            let valid = (n_stripes - base).min(64);
            let tail = if valid == 64 {
                u64::MAX
            } else {
                (1u64 << valid) - 1
            };
            for (a, slot) in in_64.iter_mut().enumerate() {
                let (mut mt, mut mf) = (0u64, 0u64);
                for b in 0..valid {
                    let kb = atom_eval(a as u32, &self.stripes[base + b]);
                    if kb.may_true {
                        mt |= 1u64 << b;
                    }
                    if kb.may_false {
                        mf |= 1u64 << b;
                    }
                }
                *slot = crate::bitmask_tape::KleeneMask64 {
                    may_true: mt,
                    may_false: mf,
                };
            }
            out[w] = tape
                .eval_kleene_u64_with_scratch(&in_64, &mut regs_64)
                .may_true
                & tail;
            w += 1;
        }
        out
    }

    /// Convenience wrapper over [`StripeCatalog::eval_zone_map_kleene_tape`] for one-sided
    /// `may_satisfy` closures (conservatively treating `may_false = true` so `NOT`/`XOR`/`ITE`
    /// never drop matching rows).
    pub fn eval_zone_map_tape(
        &self,
        tape: &crate::bitmask_tape::BitmaskPredicateTape,
        mut atom_may_satisfy: impl FnMut(u32, &StripeCatalogEntry) -> bool,
    ) -> Vec<u64> {
        self.eval_zone_map_kleene_tape(tape, None, |slot, entry| {
            crate::bitmask_tape::KleeneBool::bloom(atom_may_satisfy(slot, entry))
        })
    }
}

#[derive(Clone, Debug)]
pub struct ShreddedStripe {
    pub stripe_id: u32,
    pub row_count: u32,
    pub raw_bytes: u64,
    pub columns: Vec<(String, ColumnData, Vec<u64>, ZoneMap)>,
    pub residual_offsets: Vec<u32>,
    pub residual_bytes: Vec<u8>,
    pub residual_non_empty: u32,
    pub residual_sig512: Option<JsonSig512>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DynKind {
    Null,
    Bool,
    U64,
    I64,
    F64,
    DictStr,
    RawStr,
    Mixed,
}

struct SparseResiduals {
    entries: Vec<(usize, String, String)>,
}

impl SparseResiduals {
    fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }
    #[inline]
    fn push(&mut self, row: usize, ptr: String, val: String) {
        self.entries.push((row, ptr, val));
    }
    #[inline]
    fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

struct DynamicCol {
    pointer: String,
    non_null_count: usize,
    last_row_seen: usize,
    kind: DynKind,
    data: Option<ColumnData>,
    validity: Vec<u64>,
    last_dict_buf: [u8; 32],
    last_dict_len: u8,
    last_dict_code: u16,
    has_last_dict: bool,
}

impl DynamicCol {
    fn new(pointer: String, n_rows: usize) -> Self {
        Self {
            pointer,
            non_null_count: 0,
            last_row_seen: usize::MAX,
            kind: DynKind::Null,
            data: None,
            validity: std::vec![0u64; n_rows.div_ceil(64)],
            last_dict_buf: [0u8; 32],
            last_dict_len: 0,
            last_dict_code: 0,
            has_last_dict: false,
        }
    }
    #[inline(always)]
    fn is_valid_at(&self, row: usize) -> bool {
        ((self.validity[row >> 6] >> (row & 63)) & 1) != 0
    }
    #[inline(always)]
    fn mark_valid(&mut self, row: usize) {
        self.validity[row >> 6] |= 1u64 << (row & 63);
    }
    #[inline(always)]
    fn clear_valid(&mut self, row: usize) {
        self.validity[row >> 6] &= !(1u64 << (row & 63));
    }

    #[cold]
    #[inline(never)]
    fn init_data(&mut self, kind: DynKind, n_rows: usize) {
        self.kind = kind;
        self.data = Some(match kind {
            DynKind::U64 => ColumnData::U64(std::vec![0u64; n_rows]),
            DynKind::I64 => ColumnData::I64(std::vec![0i64; n_rows]),
            DynKind::F64 => ColumnData::F64(std::vec![0.0f64; n_rows]),
            DynKind::Bool => ColumnData::Bool(std::vec![0u64; n_rows.div_ceil(64)]),
            DynKind::DictStr => ColumnData::DictStr {
                codes: DictCodes::U8(std::vec![0u8; n_rows]),
                dict: Vec::new(),
                hash_slots: Vec::new(),
            },
            DynKind::RawStr => ColumnData::RawStr {
                spans: std::vec![(0, 0); n_rows],
                bytes: Vec::with_capacity(n_rows.min(1024) * 12),
            },
            DynKind::Null | DynKind::Mixed => return,
        });
    }

    #[cold]
    #[inline(never)]
    fn promote_u64_to_i64(&mut self, n_rows: usize) -> bool {
        let Some(ColumnData::U64(old)) = self.data.as_ref() else {
            return false;
        };
        let mut nv = std::vec![0i64; n_rows];
        for (r, &v) in old.iter().enumerate().take(n_rows) {
            if self.is_valid_at(r) {
                let Ok(i) = i64::try_from(v) else {
                    return false;
                };
                nv[r] = i;
            }
        }
        self.kind = DynKind::I64;
        self.data = Some(ColumnData::I64(nv));
        true
    }

    #[cold]
    #[inline(never)]
    fn promote_to_f64(&mut self, n_rows: usize) {
        let mut nv = std::vec![0.0f64; n_rows];
        match self.data.as_ref() {
            Some(ColumnData::U64(old)) => (0..n_rows).for_each(|r| {
                if self.is_valid_at(r) {
                    nv[r] = old[r] as f64;
                }
            }),
            Some(ColumnData::I64(old)) => (0..n_rows).for_each(|r| {
                if self.is_valid_at(r) {
                    nv[r] = old[r] as f64;
                }
            }),
            _ => {}
        }
        self.kind = DynKind::F64;
        self.data = Some(ColumnData::F64(nv));
    }

    #[cold]
    #[inline(never)]
    fn promote_dict_to_raw(&mut self, n_rows: usize) {
        let Some(ColumnData::DictStr { codes, dict, .. }) = self.data.as_ref() else {
            return;
        };
        let mut spans = std::vec![(0u32, 0u32); n_rows];
        let mut bytes = Vec::with_capacity(n_rows * 12);
        for (r, span) in spans.iter_mut().enumerate().take(n_rows) {
            if self.is_valid_at(r) {
                let c = codes.get_usize(r);
                if c < dict.len() {
                    let s = bytes.len() as u32;
                    bytes.extend_from_slice(dict[c].as_bytes());
                    *span = (s, bytes.len() as u32);
                }
            }
        }
        self.kind = DynKind::RawStr;
        self.data = Some(ColumnData::RawStr { spans, bytes });
    }

    #[cold]
    #[inline(never)]
    fn demote_to_mixed(&mut self, n_rows: usize, residuals: &mut SparseResiduals) {
        self.spill_to_residuals(n_rows, residuals);
        self.kind = DynKind::Mixed;
        self.data = None;
    }

    fn spill_to_residuals(&self, n_rows: usize, residuals: &mut SparseResiduals) {
        let Some(data) = self.data.as_ref() else {
            return;
        };
        for r in 0..n_rows {
            if self.is_valid_at(r)
                && let Some(jv) = format_cell_json(data, r)
            {
                residuals.push(r, self.pointer.clone(), jv);
            }
        }
    }

    fn push_number(&mut self, n: Number, row: usize, n_rows: usize) -> bool {
        let tgt = match (n, self.kind) {
            (Number::I64(x), DynKind::Null) if x >= 0 => {
                self.init_data(DynKind::U64, n_rows);
                DynKind::U64
            }
            (Number::U64(_), DynKind::Null) => {
                self.init_data(DynKind::U64, n_rows);
                DynKind::U64
            }
            (Number::I64(_), DynKind::Null) => {
                self.init_data(DynKind::I64, n_rows);
                DynKind::I64
            }
            (Number::I64(x), DynKind::U64) if x < 0 => {
                if !self.promote_u64_to_i64(n_rows) {
                    self.promote_to_f64(n_rows);
                }
                self.kind
            }
            (Number::U64(_), DynKind::I64) => {
                self.promote_to_f64(n_rows);
                self.kind
            }
            (Number::F64(_), DynKind::Null) => {
                self.init_data(DynKind::F64, n_rows);
                DynKind::F64
            }
            (Number::F64(_), DynKind::U64 | DynKind::I64) => {
                self.promote_to_f64(n_rows);
                self.kind
            }
            (_, k) => k,
        };
        match (n, tgt, self.data.as_mut()) {
            (Number::I64(x), DynKind::U64, Some(ColumnData::U64(v))) if x >= 0 => v[row] = x as u64,
            (Number::I64(x), DynKind::I64, Some(ColumnData::I64(v))) => v[row] = x,
            (Number::I64(x), DynKind::F64, Some(ColumnData::F64(v))) => v[row] = x as f64,
            (Number::U64(u), DynKind::U64, Some(ColumnData::U64(v))) => v[row] = u,
            (Number::U64(u), DynKind::F64, Some(ColumnData::F64(v))) => v[row] = u as f64,
            (Number::F64(f), DynKind::F64, Some(ColumnData::F64(v))) => v[row] = f,
            _ => return false,
        }
        self.mark_valid(row);
        true
    }

    #[inline(always)]
    fn push_bool(&mut self, b: bool, row: usize, n_rows: usize) -> bool {
        if self.kind == DynKind::Null {
            self.init_data(DynKind::Bool, n_rows);
        }
        if self.kind == DynKind::Bool
            && let Some(ColumnData::Bool(w)) = self.data.as_mut()
        {
            let bit = 1u64 << (row & 63);
            if b {
                w[row >> 6] |= bit;
            } else {
                w[row >> 6] &= !bit;
            }
            self.mark_valid(row);
            return true;
        }
        false
    }

    #[inline(always)]
    fn push_str(&mut self, s: &str, row: usize, n_rows: usize, cfg: ShredConfig) -> bool {
        if self.kind == DynKind::Null {
            self.init_data(DynKind::DictStr, n_rows);
        }
        if self.kind == DynKind::DictStr {
            let sat = if let Some(ColumnData::DictStr {
                codes,
                dict,
                hash_slots,
            }) = self.data.as_mut()
            {
                let sb = s.as_bytes();
                let sl = sb.len();
                let code_opt = if self.has_last_dict
                    && sl == usize::from(self.last_dict_len)
                    && &self.last_dict_buf[..sl] == sb
                    && (self.last_dict_code as usize) < dict.len()
                {
                    Some(self.last_dict_code)
                } else if let Some(c) = intern_dict(dict, hash_slots, s)
                    && dict.len() <= cfg.dict_cardinality_limit
                {
                    if sl <= self.last_dict_buf.len() {
                        self.last_dict_buf[..sl].copy_from_slice(sb);
                        self.last_dict_len = sl as u8;
                        self.last_dict_code = c;
                        self.has_last_dict = true;
                    } else {
                        self.has_last_dict = false;
                    }
                    Some(c)
                } else {
                    None
                };
                if let Some(c) = code_opt {
                    codes.set(row, c);
                    self.mark_valid(row);
                    return true;
                }
                true
            } else {
                false
            };
            if sat {
                self.promote_dict_to_raw(n_rows);
            }
        }
        if self.kind == DynKind::RawStr
            && let Some(ColumnData::RawStr { spans, bytes }) = self.data.as_mut()
        {
            let start = bytes.len() as u32;
            bytes.extend_from_slice(s.as_bytes());
            spans[row] = (start, bytes.len() as u32);
            self.mark_valid(row);
            return true;
        }
        false
    }

    #[inline(always)]
    fn observe_token(
        &mut self,
        row: usize,
        n_rows: usize,
        v: TokenValue<'_, '_, '_>,
        cfg: ShredConfig,
        residuals: &mut SparseResiduals,
        vbuf: &mut Vec<u8>,
    ) -> Result<(), JsonParseError> {
        if self.kind == DynKind::Mixed {
            let raw = v.into_compact_string()?;
            residuals.push(row, self.pointer.clone(), raw);
            return Ok(());
        }
        let b = v.peek_byte()?;
        if b != b'n' && self.last_row_seen != row {
            self.non_null_count += 1;
            self.last_row_seen = row;
        }
        match b {
            b'n' => {
                v.skip_null()?;
                if self.is_valid_at(row) {
                    self.clear_valid(row);
                }
                Ok(())
            }
            b't' | b'f' => {
                let b_val = v.as_bool()?.unwrap_or(false);
                if self.push_bool(b_val, row, n_rows) {
                    return Ok(());
                }
                self.demote_to_mixed(n_rows, residuals);
                residuals.push(
                    row,
                    self.pointer.clone(),
                    String::from(if b_val { "true" } else { "false" }),
                );
                Ok(())
            }
            b'"' => {
                if let Some(s) = v.as_str_in(vbuf)? {
                    if self.push_str(s, row, n_rows, cfg) {
                        return Ok(());
                    }
                    self.demote_to_mixed(n_rows, residuals);
                    let mut quoted = String::with_capacity(s.len() + 2);
                    quoted.push('"');
                    let _ = write_escaped(&mut quoted, s);
                    quoted.push('"');
                    residuals.push(row, self.pointer.clone(), quoted);
                }
                Ok(())
            }
            b'-' | b'0'..=b'9' => {
                if let Some(n) = v.into_number()?
                    && !self.push_number(n, row, n_rows)
                {
                    self.demote_to_mixed(n_rows, residuals);
                    let mut s = String::new();
                    let _ = write!(s, "{n}");
                    residuals.push(row, self.pointer.clone(), s);
                }
                Ok(())
            }
            _ => {
                self.demote_to_mixed(n_rows, residuals);
                let raw = v.into_compact_string()?;
                residuals.push(row, self.pointer.clone(), raw);
                Ok(())
            }
        }
    }
}

fn format_cell_json(data: &ColumnData, row: usize) -> Option<String> {
    let mut out = String::new();
    match data {
        ColumnData::U64(v) => {
            let _ = write!(out, "{}", v[row]);
        }
        ColumnData::I64(v) => {
            let _ = write!(out, "{}", v[row]);
        }
        ColumnData::F64(v) => {
            let _ = write!(out, "{}", v[row]);
        }
        ColumnData::Bool(words) => out.push_str(if ((words[row >> 6] >> (row & 63)) & 1) != 0 {
            "true"
        } else {
            "false"
        }),
        ColumnData::DictStr { codes, dict, .. } => {
            out.push('"');
            let _ = write_escaped(&mut out, &dict[codes.get_usize(row)]);
            out.push('"');
        }
        ColumnData::RawStr { spans, bytes } => {
            let (s, e) = spans[row];
            let text = core::str::from_utf8(&bytes[s as usize..e as usize]).ok()?;
            out.push('"');
            let _ = write_escaped(&mut out, text);
            out.push('"');
        }
    }
    Some(out)
}

fn decode_pointer_segment(raw: &str) -> String {
    let mut out = String::new();
    if crate::index_parser::decode_rfc6901_segment_into(raw, &mut out).is_ok() {
        return out;
    }
    out.clear();
    out.reserve(raw.len());
    let mut chars = raw.chars();
    while let Some(c) = chars.next() {
        if c == '~' {
            match chars.next() {
                Some('0') => out.push('~'),
                Some('1') => out.push('/'),
                Some(other) => {
                    out.push('~');
                    out.push(other);
                }
                None => out.push('~'),
            }
        } else {
            out.push(c);
        }
    }
    out
}

/// Serialize `(pointer, raw_json_val)` entries sorted by pointer directly into nested JSON without `JsonTree`.
fn emit_sorted_pointer_kvs(entries: &mut [(String, String)], out: &mut String) {
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    let mut cur_path: Vec<String> = Vec::new();
    let mut first_at_depth: Vec<bool> = std::vec![true];
    out.push('{');
    for (ptr, val) in entries.iter() {
        let rest = ptr.strip_prefix('/').unwrap_or(ptr);
        let segs: Vec<String> = rest.split('/').map(decode_pointer_segment).collect();
        let parent_len = segs.len().saturating_sub(1);
        let mut common = 0usize;
        while common < cur_path.len() && common < parent_len && cur_path[common] == segs[common] {
            common += 1;
        }
        while cur_path.len() > common {
            out.push('}');
            cur_path.pop();
            first_at_depth.pop();
        }
        while cur_path.len() < parent_len {
            let d = cur_path.len();
            if !first_at_depth[d] {
                out.push(',');
            }
            first_at_depth[d] = false;
            out.push('"');
            let _ = write_escaped(out, &segs[d]);
            out.push_str("\":{");
            cur_path.push(segs[d].clone());
            first_at_depth.push(true);
        }
        let d = cur_path.len();
        if !first_at_depth[d] {
            out.push(',');
        }
        first_at_depth[d] = false;
        out.push('"');
        let _ = write_escaped(out, segs.last().map(String::as_str).unwrap_or(""));
        out.push_str("\":");
        out.push_str(val);
    }
    while !cur_path.is_empty() {
        out.push('}');
        cur_path.pop();
    }
    out.push('}');
}

struct ColTable {
    cols: Vec<DynamicCol>,
    map: HashMap<String, usize>,
}

impl ColTable {
    fn new() -> Self {
        Self {
            cols: Vec::new(),
            map: HashMap::new(),
        }
    }
    fn get_or_insert(&mut self, pointer: &str, n_rows: usize) -> usize {
        if let Some(&idx) = self.map.get(pointer) {
            return idx;
        }
        let idx = self.cols.len();
        let key = String::from(pointer);
        self.cols.push(DynamicCol::new(key.clone(), n_rows));
        self.map.insert(key, idx);
        idx
    }
}

struct ShredState<'a> {
    n_rows: usize,
    cfg: ShredConfig,
    table: &'a mut ColTable,
    residuals: &'a mut SparseResiduals,
    ptr_buf: String,
}

fn shred_token_object(
    val: TokenValue<'_, '_, '_>,
    depth: u8,
    row: usize,
    st: &mut ShredState<'_>,
    kbuf: &mut Vec<u8>,
    vbuf: &mut Vec<u8>,
    pred_col: &mut [u16; 32],
) -> Result<bool, JsonParseError> {
    let base_len = st.ptr_buf.len();
    let mut had_field = false;
    let mut field_pos = 0usize;
    let mut obj = val.object()?;
    while let Some((k, child)) = obj.next_field_in(kbuf)? {
        had_field = true;
        let is_nested = depth < st.cfg.max_shred_depth && child.peek_byte()? == b'{';
        if !is_nested && depth == 1 && !k.bytes().any(|b| b == b'~' || b == b'/') && field_pos < 32
        {
            let pc = pred_col[field_pos] as usize;
            if pc < st.table.cols.len()
                && st.table.cols[pc].pointer.as_bytes().get(1..) == Some(k.as_bytes())
            {
                st.table.cols[pc].observe_token(
                    row,
                    st.n_rows,
                    child,
                    st.cfg,
                    st.residuals,
                    vbuf,
                )?;
                field_pos += 1;
                continue;
            }
        }
        st.ptr_buf.truncate(base_len);
        push_escaped_pointer_segment(&mut st.ptr_buf, k);
        if is_nested {
            if shred_token_object(child, depth + 1, row, st, kbuf, vbuf, pred_col)? {
                field_pos += 1;
                continue;
            }
            let col_idx = st.table.get_or_insert(&st.ptr_buf, st.n_rows);
            st.table.cols[col_idx].demote_to_mixed(st.n_rows, st.residuals);
            st.residuals
                .push(row, st.ptr_buf.clone(), String::from("{}"));
            field_pos += 1;
            continue;
        }
        let col_idx = st.table.get_or_insert(&st.ptr_buf, st.n_rows);
        if depth == 1 && field_pos < 32 {
            pred_col[field_pos] = col_idx.min(u16::MAX as usize - 1) as u16;
        }
        st.table.cols[col_idx].observe_token(row, st.n_rows, child, st.cfg, st.residuals, vbuf)?;
        field_pos += 1;
    }
    st.ptr_buf.truncate(base_len);
    Ok(had_field)
}

fn collect_lazy_leaves(
    obj: LazyValue<'_, '_>,
    ptr_buf: &mut String,
    out: &mut Vec<(String, String)>,
) -> Result<bool, JsonParseError> {
    let base_len = ptr_buf.len();
    let mut had = false;
    obj.object_entries(|k, mut v| {
        had = true;
        ptr_buf.truncate(base_len);
        push_escaped_pointer_segment(ptr_buf, &k);
        if v.is_object()? {
            if !collect_lazy_leaves(v, ptr_buf, out)? {
                ptr_buf.truncate(base_len);
                push_escaped_pointer_segment(ptr_buf, &k);
                out.push((ptr_buf.clone(), String::from("{}")));
            }
        } else {
            let raw = v.to_compact_string()?;
            out.push((ptr_buf.clone(), raw));
        }
        Ok(true)
    })?;
    ptr_buf.truncate(base_len);
    Ok(had)
}

pub(crate) fn compute_zone_map(
    data: &ColumnData,
    validity: &[u64],
    row_count: u32,
    build_raw_sig512: bool,
) -> ZoneMap {
    let valid_at = |r: usize| ((validity[r >> 6] >> (r & 63)) & 1) != 0;
    let total = row_count as usize;
    macro_rules! int_zm {
        ($vals:expr, $ty:ty, $sum_ty:ty, $var:ident) => {{
            let (mut lo, mut hi, mut nulls, mut sum, mut bf) =
                (<$ty>::MAX, <$ty>::MIN, 0u32, 0 as $sum_ty, [0u64; 8]);
            for (r, &v) in $vals.iter().enumerate().take(total) {
                if valid_at(r) {
                    lo = lo.min(v);
                    hi = hi.max(v);
                    sum += <$sum_ty>::from(v);
                    bloom512_insert(&mut bf, v as u64);
                } else {
                    nulls += 1;
                }
            }
            if nulls == row_count {
                (lo, hi) = (0, 0);
            }
            let ones: u32 = bf.iter().map(|w| w.count_ones()).sum();
            ZoneMap::$var {
                min: lo,
                max: hi,
                null_count: nulls,
                sum_hint: sum,
                bloom512: (nulls < row_count && lo < hi && ones <= 448).then_some(bf),
            }
        }};
    }
    match data {
        ColumnData::U64(vals) => int_zm!(vals, u64, u128, U64),
        ColumnData::I64(vals) => int_zm!(vals, i64, i128, I64),
        ColumnData::F64(vals) => {
            let (mut lo, mut hi, mut nulls, mut has_nan, mut sum) =
                (f64::INFINITY, f64::NEG_INFINITY, 0u32, false, 0.0f64);
            for (r, &v) in vals.iter().enumerate().take(total) {
                if valid_at(r) {
                    if v.is_nan() {
                        has_nan = true;
                    } else {
                        lo = lo.min(v);
                        hi = hi.max(v);
                        sum += v;
                    }
                } else {
                    nulls += 1;
                }
            }
            if nulls == row_count || (!lo.is_finite() && !hi.is_finite()) {
                (lo, hi) = (0.0, 0.0);
            }
            ZoneMap::F64 {
                min: lo,
                max: hi,
                null_count: nulls,
                has_nan,
                sum_hint: Some(sum),
            }
        }
        ColumnData::Bool(words) => {
            let (mut t, mut f, mut nulls) = (0u32, 0u32, 0u32);
            for r in 0..total {
                if valid_at(r) {
                    if ((words[r >> 6] >> (r & 63)) & 1) != 0 {
                        t += 1;
                    } else {
                        f += 1;
                    }
                } else {
                    nulls += 1;
                }
            }
            ZoneMap::Bool {
                true_count: t,
                false_count: f,
                null_count: nulls,
            }
        }
        ColumnData::DictStr { codes, dict, .. } => {
            let mut present_mask = std::vec![0u64; dict.len().div_ceil(64).max(1)];
            let mut nulls = 0u32;
            for r in 0..total {
                let c = codes.get_usize(r);
                if valid_at(r) && c < dict.len() {
                    present_mask[c >> 6] |= 1u64 << (c & 63);
                } else {
                    nulls += 1;
                }
            }
            let sig512 = if build_raw_sig512 {
                let mut acc = [0u64; 8];
                let mut any = false;
                for (i, s) in dict.iter().enumerate() {
                    if ((present_mask[i >> 6] >> (i & 63)) & 1) != 0 && s.len() >= 4 {
                        let sg = build_sig512(s.as_bytes()).into_words();
                        for (a, w) in acc.iter_mut().zip(sg) {
                            *a |= w;
                        }
                        any = true;
                    }
                }
                any.then(|| JsonSig512::from_words(acc))
            } else {
                None
            };
            ZoneMap::DictStr {
                dict: dict.clone(),
                present_mask,
                null_count: nulls,
                sig512,
            }
        }
        ColumnData::RawStr { spans, bytes } => {
            let (mut min_len, mut max_len, mut nulls, mut acc, mut any) =
                (u32::MAX, 0u32, 0u32, [0u64; 8], false);
            for (r, &(s, e)) in spans.iter().enumerate().take(total) {
                if valid_at(r) {
                    let len = e.saturating_sub(s);
                    min_len = min_len.min(len);
                    max_len = max_len.max(len);
                    if build_raw_sig512 && len >= 4 {
                        for (a, w) in acc
                            .iter_mut()
                            .zip(build_sig512(&bytes[s as usize..e as usize]).into_words())
                        {
                            *a |= w;
                        }
                        any = true;
                    }
                } else {
                    nulls += 1;
                }
            }
            if nulls == row_count {
                min_len = 0;
            }
            ZoneMap::RawStr {
                min_len,
                max_len,
                null_count: nulls,
                sig512: any.then(|| JsonSig512::from_words(acc)),
            }
        }
    }
}

impl ShreddedStripe {
    /// Emit standard `.tvs` binary file header (`16` bytes + metadata) shared by [`Self::encode`] and lazy store creation.
    pub(crate) fn write_header(stripe_id: u32, row_count: u32, raw_bytes: u64, out: &mut Vec<u8>) {
        out.extend_from_slice(STRIPE_MAGIC);
        out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        out.extend_from_slice(&stripe_id.to_le_bytes());
        out.extend_from_slice(&row_count.to_le_bytes());
        out.extend_from_slice(&raw_bytes.to_le_bytes());
    }

    fn finish_shredding(
        stripe_id: u32,
        n_rows: usize,
        raw_bytes: u64,
        table: ColTable,
        mut residuals: SparseResiduals,
        non_object_rows: Vec<(usize, String)>,
        cfg: ShredConfig,
    ) -> Self {
        let min_rows = (n_rows * usize::from(cfg.min_freq_pct)).div_ceil(100);
        let mut candidates: Vec<DynamicCol> = Vec::new();
        for col in table.cols {
            let promotable = col.non_null_count >= min_rows
                && col.non_null_count > 0
                && !matches!(col.kind, DynKind::Null | DynKind::Mixed)
                && col.data.is_some();
            if promotable {
                candidates.push(col);
            } else {
                col.spill_to_residuals(n_rows, &mut residuals);
            }
        }
        if candidates.len() > cfg.max_columns {
            // Exact top-max_columns selection by non-null density (O(C)), preventing alphabetical
            // eviction of dense columns like `/ts` or `/user_id` by sparse `/aa_*` keys.
            candidates.select_nth_unstable_by(cfg.max_columns, |a, b| {
                b.non_null_count
                    .cmp(&a.non_null_count)
                    .then_with(|| a.pointer.cmp(&b.pointer))
            });
            for col in candidates.drain(cfg.max_columns..) {
                col.spill_to_residuals(n_rows, &mut residuals);
            }
        }
        candidates.sort_by(|a, b| a.pointer.cmp(&b.pointer));

        let columns: Vec<(String, ColumnData, Vec<u64>, ZoneMap)> = candidates
            .into_iter()
            .map(|c| {
                let data = c.data.expect("promotable column has data");
                let zm = compute_zone_map(&data, &c.validity, n_rows as u32, cfg.build_raw_sig512);
                (c.pointer, data, c.validity, zm)
            })
            .collect();

        if residuals.is_empty() && non_object_rows.is_empty() {
            return Self {
                stripe_id,
                row_count: n_rows as u32,
                raw_bytes,
                columns,
                residual_offsets: std::vec![0u32; n_rows + 1],
                residual_bytes: Vec::new(),
                residual_non_empty: 0,
                residual_sig512: None,
            };
        }

        // O(n_rows + E) flat bucket distribution by row index.
        let mut row_buckets =
            crate::bpath_prim::SwarBucketArena::with_buckets(n_rows, residuals.entries.len());
        for (idx, &(r, _, _)) in residuals.entries.iter().enumerate() {
            if r < n_rows {
                row_buckets.push_fifo(r, idx as u32);
            }
        }
        let mut residual_offsets = Vec::with_capacity(n_rows + 1);
        residual_offsets.push(0u32);
        let mut residual_bytes = Vec::new();
        let mut residual_non_empty = 0u32;
        let mut non_obj_iter = non_object_rows.into_iter().peekable();
        let mut row_entries = Vec::new();
        let mut row_json = String::new();

        for r in 0..n_rows {
            row_entries.clear();
            for e_idx in row_buckets.iter_bucket(r) {
                let (_, ptr, val) = std::mem::take(&mut residuals.entries[e_idx as usize]);
                row_entries.push((ptr, val));
            }
            if let Some(&(nr, _)) = non_obj_iter.peek()
                && nr == r
            {
                let (_, raw) = non_obj_iter.next().unwrap();
                residual_bytes.extend_from_slice(raw.as_bytes());
                residual_non_empty += 1;
            } else if !row_entries.is_empty() {
                row_json.clear();
                emit_sorted_pointer_kvs(&mut row_entries, &mut row_json);
                residual_bytes.extend_from_slice(row_json.as_bytes());
                residual_non_empty += 1;
            }
            residual_offsets.push(residual_bytes.len() as u32);
        }

        let residual_sig512 = (cfg.build_raw_sig512 && residual_bytes.len() >= 4)
            .then(|| build_sig512(&residual_bytes));
        Self {
            stripe_id,
            row_count: n_rows as u32,
            raw_bytes,
            columns,
            residual_offsets,
            residual_bytes,
            residual_non_empty,
            residual_sig512,
        }
    }

    /// **Single-pass** lossless auto-shredding of a raw NDJSON byte slice via [`TokenOndemand`]
    /// in 16 KiB L1D windows (zero line copies, sparse residuals).
    pub(crate) fn from_ndjson_slice(
        stripe_id: u32,
        slice: &str,
        n_rows: usize,
        raw_bytes: u64,
        cfg: ShredConfig,
        scratch: &mut ParserScratch,
    ) -> Result<Self, JsonParseError> {
        let mut table = ColTable::new();
        let mut residuals = SparseResiduals::new();
        let mut non_object_rows: Vec<(usize, String)> = Vec::new();
        let mut st = ShredState {
            n_rows,
            cfg,
            table: &mut table,
            residuals: &mut residuals,
            ptr_buf: String::with_capacity(64),
        };
        let (mut kbuf, mut vbuf) = (Vec::with_capacity(64), Vec::with_capacity(64));
        let mut pred_col = [u16::MAX; 32];
        let mut row = 0usize;
        for_each_ndjson_token_batch(slice, scratch, |doc| {
            let r = row;
            row += 1;
            if doc.peek_byte()? == b'{' {
                st.ptr_buf.clear();
                let _ =
                    shred_token_object(doc, 1, r, &mut st, &mut kbuf, &mut vbuf, &mut pred_col)?;
            } else {
                non_object_rows.push((r, doc.into_compact_string()?));
            }
            Ok(true)
        })?;
        Ok(Self::finish_shredding(
            stripe_id,
            row,
            raw_bytes,
            table,
            residuals,
            non_object_rows,
            cfg,
        ))
    }

    /// **Single-pass** lossless auto-shredding of `lines` into typed columns + `_residual` in 16 KiB L1D batches.
    pub fn from_ndjson_lines(
        stripe_id: u32,
        lines: &[&str],
        cfg: ShredConfig,
    ) -> Result<Self, JsonParseError> {
        let cap: usize = lines.iter().map(|s| s.len() + 1).sum();
        let mut buf = String::with_capacity(cap);
        for l in lines {
            buf.push_str(l);
            buf.push('\n');
        }
        let mut scratch = ParserScratch::for_tokens(16 * 1024);
        Self::from_ndjson_slice(
            stripe_id,
            &buf,
            lines.len(),
            buf.len() as u64,
            cfg,
            &mut scratch,
        )
    }

    pub fn from_batch(
        stripe_id: u32,
        plan: &ProjectionPlan,
        batch: &ColumnBatch,
        raw_bytes: u64,
        build_raw_sig512: bool,
    ) -> Self {
        let row_count = batch.len() as u32;
        let columns = plan
            .cols()
            .iter()
            .enumerate()
            .map(|(idx, c)| {
                let (data, val) = (batch.cols[idx].clone(), batch.validity[idx].clone());
                let zm = compute_zone_map(&data, &val, row_count, build_raw_sig512);
                (c.pointer.clone(), data, val, zm)
            })
            .collect();
        Self {
            stripe_id,
            row_count,
            raw_bytes,
            columns,
            residual_offsets: std::vec![0u32; batch.len() + 1],
            residual_bytes: Vec::new(),
            residual_non_empty: 0,
            residual_sig512: None,
        }
    }

    pub fn reconstruct_row_json(&self, row: usize) -> Option<String> {
        if row >= self.row_count as usize {
            return None;
        }
        let (rs, re) = (
            self.residual_offsets[row] as usize,
            self.residual_offsets[row + 1] as usize,
        );
        let res_slice = &self.residual_bytes[rs..re];
        if !res_slice.is_empty() && !res_slice.starts_with(b"{") {
            return String::from_utf8(res_slice.to_vec()).ok();
        }
        let mut entries: Vec<(String, String)> = Vec::new();
        for (ptr, data, val, _) in &self.columns {
            if ((val[row >> 6] >> (row & 63)) & 1) == 0 {
                continue;
            }
            if let Some(jv) = format_cell_json(data, row) {
                entries.push((ptr.clone(), jv));
            }
        }
        if !res_slice.is_empty() {
            let res_str = core::str::from_utf8(res_slice).ok()?;
            let mut sc = ParserScratch::for_slim(res_str.len());
            let mut od = LazyOndemand::from_scratch(res_str, &mut sc).ok()?;
            let root = od.root().ok()?;
            let mut ptr_buf = String::with_capacity(64);
            let _ = collect_lazy_leaves(root, &mut ptr_buf, &mut entries).ok()?;
        }
        let mut out = String::new();
        emit_sorted_pointer_kvs(&mut entries, &mut out);
        Some(out)
    }

    pub fn encode(&self) -> (Vec<u8>, StripeFooter) {
        let mut out = Vec::with_capacity(self.raw_bytes as usize / 2 + 512);
        Self::write_header(self.stripe_id, self.row_count, self.raw_bytes, &mut out);

        let mut col_descs = Vec::with_capacity(self.columns.len());
        let mut col_buf = Vec::new();
        for (ptr, data, val, zm) in &self.columns {
            col_buf.clear();
            let (dict_width, encoding_tag) =
                encode_column_data(data, self.row_count, val, &mut col_buf);
            let data_offset = out.len() as u64;
            let data_len = col_buf.len() as u64;
            let data_crc32 = crc32_ieee(&col_buf);
            out.extend_from_slice(&col_buf);

            let (validity_offset, validity_len) = if zm.null_count() == 0 {
                (0u64, 0u64)
            } else {
                let off = out.len() as u64;
                let nw = (self.row_count as usize).div_ceil(64);
                for &w in val.iter().take(nw) {
                    out.extend_from_slice(&w.to_le_bytes());
                }
                (off, (nw * 8) as u64)
            };

            col_descs.push(ColumnDescriptor {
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

        let res_offset = out.len() as u64;
        if self.residual_non_empty > 0 {
            for &off in &self.residual_offsets {
                out.extend_from_slice(&off.to_le_bytes());
            }
            out.extend_from_slice(&self.residual_bytes);
        }
        let res_len = out.len() as u64 - res_offset;
        let residual = ResidualDescriptor {
            data_offset: res_offset,
            data_len: res_len,
            data_crc32: crc32_ieee(&out[res_offset as usize..]),
            non_empty_count: self.residual_non_empty,
            sig512: self.residual_sig512,
        };
        let footer = StripeFooter {
            stripe_id: self.stripe_id,
            row_count: self.row_count,
            raw_bytes: self.raw_bytes,
            columns: col_descs,
            residual,
        };
        let footer_offset = out.len() as u64;
        let footer_start = out.len();
        encode_footer(&footer, &mut out);
        let footer_crc32 = crc32_ieee(&out[footer_start..]);
        out.extend_from_slice(&footer_offset.to_le_bytes());
        out.extend_from_slice(&footer_crc32.to_le_bytes());
        (out, footer)
    }

    pub fn decode_footer(bytes: &[u8]) -> Result<StripeFooter, &'static str> {
        if bytes.len() < 40 {
            return Err("invalid stripe header");
        }
        let hdr = &bytes[0..8];
        let v1 = if hdr == STRIPE_MAGIC {
            false
        } else if hdr == STRIPE_MAGIC_V1 {
            true
        } else {
            return Err("invalid stripe header");
        };
        let ver = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        if (v1 && ver != FORMAT_VERSION_V1) || (!v1 && ver != FORMAT_VERSION) {
            return Err("unsupported stripe version");
        }
        let tail = &bytes[bytes.len() - 12..];
        let f_off = usize::try_from(u64::from_le_bytes(tail[0..8].try_into().unwrap()))
            .map_err(|_| "footer offset overflow")?;
        let expected_crc = u32::from_le_bytes(tail[8..12].try_into().unwrap());
        let f_end = bytes.len() - 12;
        if f_off > f_end {
            return Err("footer offset out of bounds");
        }
        let f_slice = &bytes[f_off..f_end];
        if crc32_ieee(f_slice) != expected_crc {
            return Err("stripe footer crc32 mismatch");
        }
        decode_footer_slice(f_slice, v1)
    }

    pub fn decode_column_from_blob(
        desc: &ColumnDescriptor,
        row_count: u32,
        data_blob: &[u8],
        validity_blob: &[u8],
    ) -> Result<(ColumnData, Vec<u64>), &'static str> {
        Self::decode_column_from_blob_checked(desc, row_count, data_blob, validity_blob, true)
    }

    pub(crate) fn decode_column_from_blob_checked(
        desc: &ColumnDescriptor,
        row_count: u32,
        data_blob: &[u8],
        validity_blob: &[u8],
        verify_crc: bool,
    ) -> Result<(ColumnData, Vec<u64>), &'static str> {
        if verify_crc && crc32_ieee(data_blob) != desc.data_crc32 {
            return Err("column data crc32 mismatch");
        }
        let n = row_count as usize;
        if n > MAX_STRIPE_ROWS {
            return Err("stripe row_count exceeds maximum");
        }
        let nw = n.div_ceil(64);
        let val_bytes = nw.checked_mul(8).ok_or("validity size overflow")?;
        let validity = if desc.validity_len == 0 {
            let mut v = std::vec![u64::MAX; nw];
            if let Some(last) = v.last_mut()
                && (n & 63) != 0
            {
                *last = (1u64 << (n & 63)) - 1;
            }
            v
        } else {
            if validity_blob.len() < val_bytes {
                return Err("column validity truncated");
            }
            validity_blob[..val_bytes]
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&c| u64::from_le_bytes(c))
                .collect()
        };

        let mut cur = Cursor(data_blob);
        let data = match desc.kind {
            ColKind::U64 => ColumnData::U64(decode_u64_words(&mut cur, n, desc.encoding_tag)?),
            ColKind::I64 => ColumnData::I64(
                decode_u64_words(&mut cur, n, desc.encoding_tag)?
                    .into_iter()
                    .map(|x| x as i64)
                    .collect(),
            ),
            ColKind::F64 => ColumnData::F64(
                decode_u64_words(&mut cur, n, desc.encoding_tag)?
                    .into_iter()
                    .map(f64::from_bits)
                    .collect(),
            ),
            ColKind::Bool => {
                let bytes = cur.take(val_bytes, "bool column truncated")?;
                let v = bytes
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|&c| u64::from_le_bytes(c))
                    .collect();
                ColumnData::Bool(v)
            }
            ColKind::DictStr => {
                let ZoneMap::DictStr { dict, .. } = &desc.zone_map else {
                    return Err("dict zone map mismatch");
                };
                let codes = if dict.len() <= 256 {
                    match desc.dict_width {
                        DICT_WIDTH_1BIT => {
                            let words = cur
                                .take(val_bytes, "dict 1bit column truncated")?
                                .as_chunks::<8>()
                                .0;
                            let mut c8 = Vec::with_capacity(n);
                            for r in 0..n {
                                c8.push(
                                    ((u64::from_le_bytes(words[r >> 6]) >> (r & 63)) & 1) as u8,
                                );
                            }
                            DictCodes::U8(c8)
                        }
                        DICT_WIDTH_2BIT => {
                            let bytes = cur.take(n.div_ceil(4), "dict 2bit column truncated")?;
                            let mut c8 = Vec::with_capacity(n);
                            for r in 0..n {
                                c8.push((bytes[r >> 2] >> (2 * (r & 3))) & 3);
                            }
                            DictCodes::U8(c8)
                        }
                        DICT_WIDTH_4BIT => {
                            let bytes = cur.take(n.div_ceil(2), "dict 4bit column truncated")?;
                            let mut c8 = Vec::with_capacity(n);
                            for r in 0..n {
                                c8.push((bytes[r >> 1] >> (4 * (r & 1))) & 0xF);
                            }
                            DictCodes::U8(c8)
                        }
                        _ => {
                            let bytes = cur.take(n, "dict u8 column truncated")?;
                            DictCodes::U8(bytes.to_vec())
                        }
                    }
                } else {
                    let need = n.checked_mul(2).ok_or("dict u16 size overflow")?;
                    let bytes = cur.take(need, "dict u16 column truncated")?;
                    let c16 = bytes
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|&c| u16::from_le_bytes(c))
                        .collect();
                    DictCodes::U16(c16)
                };
                ColumnData::DictStr {
                    codes,
                    dict: dict.clone(),
                    hash_slots: Vec::new(),
                }
            }
            ColKind::RawStr => {
                let span_bytes = n.checked_mul(8).ok_or("raw spans size overflow")?;
                let raw_spans = cur.take(span_bytes, "raw spans truncated")?;
                let spans: Vec<(u32, u32)> = raw_spans
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|c| {
                        (
                            u32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                            u32::from_le_bytes([c[4], c[5], c[6], c[7]]),
                        )
                    })
                    .collect();
                let bytes = cur.0.to_vec();
                if spans
                    .iter()
                    .any(|&(s, e)| s > e || (e as usize) > bytes.len())
                {
                    return Err("raw span out of bounds");
                }
                ColumnData::RawStr { spans, bytes }
            }
        };
        Ok((data, validity))
    }

    pub fn decode_full(bytes: &[u8]) -> Result<Self, &'static str> {
        let footer = Self::decode_footer(bytes)?;
        let mut columns = Vec::with_capacity(footer.columns.len());
        for c in &footer.columns {
            let ds = usize::try_from(c.data_offset).map_err(|_| "offset overflow")?;
            let dl = usize::try_from(c.data_len).map_err(|_| "len overflow")?;
            let data_blob = bytes
                .get(ds..ds.checked_add(dl).ok_or("offset add overflow")?)
                .ok_or("column data out of bounds")?;
            let val_blob = if c.validity_len == 0 {
                &[][..]
            } else {
                let vs = usize::try_from(c.validity_offset).map_err(|_| "offset overflow")?;
                let vl = usize::try_from(c.validity_len).map_err(|_| "len overflow")?;
                bytes
                    .get(vs..vs.checked_add(vl).ok_or("offset add overflow")?)
                    .ok_or("column validity out of bounds")?
            };
            let (data, val) =
                Self::decode_column_from_blob(c, footer.row_count, data_blob, val_blob)?;
            columns.push((c.pointer.clone(), data, val, c.zone_map.clone()));
        }

        let rs = usize::try_from(footer.residual.data_offset).map_err(|_| "offset overflow")?;
        let rl = usize::try_from(footer.residual.data_len).map_err(|_| "len overflow")?;
        let r_blob = bytes
            .get(rs..rs.checked_add(rl).ok_or("offset add overflow")?)
            .ok_or("residual out of bounds")?;
        if crc32_ieee(r_blob) != footer.residual.data_crc32 {
            return Err("residual crc32 mismatch");
        }
        let n = footer.row_count as usize;
        if n > MAX_STRIPE_ROWS {
            return Err("stripe row_count exceeds maximum");
        }
        let n_plus_1 = n.checked_add(1).ok_or("residual row_count overflow")?;
        let (residual_offsets, residual_bytes) = if footer.residual.non_empty_count == 0 {
            (std::vec![0u32; n_plus_1], Vec::new())
        } else {
            let off_bytes = n_plus_1.checked_mul(4).ok_or("residual offsets overflow")?;
            if r_blob.len() < off_bytes {
                return Err("residual offsets truncated");
            }
            let offs: Vec<u32> = r_blob[..off_bytes]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| u32::from_le_bytes(c))
                .collect();
            let payload = r_blob[off_bytes..].to_vec();
            if !offs.windows(2).all(|w| w[0] <= w[1])
                || offs.last().copied().unwrap_or(0) as usize > payload.len()
            {
                return Err("residual offsets out of bounds");
            }
            (offs, payload)
        };
        Ok(Self {
            stripe_id: footer.stripe_id,
            row_count: footer.row_count,
            raw_bytes: footer.raw_bytes,
            columns,
            residual_offsets,
            residual_bytes,
            residual_non_empty: footer.residual.non_empty_count,
            residual_sig512: footer.residual.sig512,
        })
    }
}

#[inline]
fn pack_bits(vals: &[u64], bw: u8, out: &mut Vec<u8>) {
    if bw == 0 || vals.is_empty() {
        return;
    }
    let (mut acc, mut bits) = (0u128, 0u32);
    let mask = if bw == 64 { u64::MAX } else { (1u64 << bw) - 1 };
    for &v in vals {
        acc |= u128::from(v & mask) << bits;
        bits += u32::from(bw);
        while bits >= 8 {
            out.push((acc & 0xFF) as u8);
            acc >>= 8;
            bits -= 8;
        }
    }
    if bits > 0 {
        out.push((acc & 0xFF) as u8);
    }
}

#[inline]
fn unpack_bits(
    cur: &mut Cursor<'_>,
    n: usize,
    bw: u8,
    out: &mut Vec<u64>,
) -> Result<(), &'static str> {
    if n > MAX_STRIPE_ROWS {
        return Err("stripe row_count exceeds maximum");
    }
    if bw == 0 {
        out.resize(n, 0);
        return Ok(());
    }
    if bw > 64 {
        return Err("invalid bit width");
    }
    let nbits = u64::try_from(n)
        .ok()
        .and_then(|v| v.checked_mul(u64::from(bw)))
        .ok_or("packed bits overflow")?;
    let nbytes = usize::try_from(nbits.div_ceil(8)).map_err(|_| "packed bits overflow")?;
    let bytes = cur.take(nbytes, "packed bits truncated")?;
    out.reserve(n);
    let base_len = out.len();
    match bw {
        4 => {
            let pairs = n / 2;
            unsafe {
                let mut dst = out.as_mut_ptr().add(base_len);
                for &b in &bytes[..pairs] {
                    dst.write(u64::from(b & 0x0F));
                    dst.add(1).write(u64::from(b >> 4));
                    dst = dst.add(2);
                }
                if (n & 1) != 0 {
                    dst.write(u64::from(bytes[pairs] & 0x0F));
                }
                out.set_len(base_len + n);
            }
            return Ok(());
        }
        8 => {
            unsafe {
                let mut dst = out.as_mut_ptr().add(base_len);
                for &b in &bytes[..n] {
                    dst.write(u64::from(b));
                    dst = dst.add(1);
                }
                out.set_len(base_len + n);
            }
            return Ok(());
        }
        16 => {
            unsafe {
                let mut dst = out.as_mut_ptr().add(base_len);
                for c in bytes[..n * 2].as_chunks::<2>().0 {
                    dst.write(u64::from(u16::from_le_bytes(*c)));
                    dst = dst.add(1);
                }
                out.set_len(base_len + n);
            }
            return Ok(());
        }
        32 => {
            unsafe {
                let mut dst = out.as_mut_ptr().add(base_len);
                for c in bytes[..n * 4].as_chunks::<4>().0 {
                    dst.write(u64::from(u32::from_le_bytes(*c)));
                    dst = dst.add(1);
                }
                out.set_len(base_len + n);
            }
            return Ok(());
        }
        64 => {
            unsafe {
                let mut dst = out.as_mut_ptr().add(base_len);
                for c in bytes[..n * 8].as_chunks::<8>().0 {
                    dst.write(u64::from_le_bytes(*c));
                    dst = dst.add(1);
                }
                out.set_len(base_len + n);
            }
            return Ok(());
        }
        _ => {}
    }
    let mask = (1u64 << bw) - 1;
    let (mut acc, mut bits, mut bi) = (0u128, 0u32, 0usize);
    out.reserve(n);
    for _ in 0..n {
        while bits < u32::from(bw) && bi < bytes.len() {
            acc |= u128::from(bytes[bi]) << bits;
            bits += 8;
            bi += 1;
        }
        out.push((acc as u64) & mask);
        acc >>= bw;
        bits -= u32::from(bw);
    }
    Ok(())
}

fn try_encode_int_dict(vals: &[u64], out: &mut Vec<u8>) -> bool {
    if vals.len() < 64 {
        return false;
    }
    let (mut dict, mut dict_len) = ([0u64; 256], 0usize);
    let mut slots = [u16::MAX; 512];
    let mut codes = Vec::with_capacity(vals.len());
    for &v in vals {
        let mut h = ((v.wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> 55) as usize;
        let code = loop {
            let s = slots[h];
            if s == u16::MAX {
                if dict_len >= 256 {
                    return false;
                }
                let idx = dict_len as u16;
                dict[dict_len] = v;
                dict_len += 1;
                slots[h] = idx;
                break idx;
            }
            if dict[s as usize] == v {
                break s;
            }
            h = (h + 1) & 511;
        };
        codes.push(u64::from(code));
    }
    let bw = match dict_len {
        0..=1 => 0u8,
        2 => 1,
        3..=4 => 2,
        5..=16 => 4,
        _ => 8,
    };
    let est = 3 + dict_len * 8 + (vals.len() * bw as usize).div_ceil(8);
    if est >= vals.len() * 8 {
        return false;
    }
    out.extend_from_slice(&(dict_len as u16).to_le_bytes());
    for &d in &dict[..dict_len] {
        out.extend_from_slice(&d.to_le_bytes());
    }
    out.push(bw);
    pack_bits(&codes, bw, out);
    true
}

/// Exact single-pass minimum-byte-cost numeric column encoder with:
/// - Null-slot normalization (null rows adopt `prev_valid` so nulls never poison RLE/DELTA/FOR)
/// - Signed `I64` wrapping FOR (`range = max_i64 - min_i64`, 100% wire-compatible with `ENC_FOR_PACKED`)
/// - Bit-exact `RLE` enabled for `U64`, `I64`, and `F64`
/// - Exact argmin byte-size selection across `{RLE, INT_DICT, DELTA, FOR, RAW}`.
///
/// `kind_tag`: `0 = U64`, `1 = I64`, `2 = F64`.
fn encode_u64_words(vals: &[u64], validity: &[u64], kind_tag: u8, out: &mut Vec<u8>) -> u8 {
    let n = vals.len();
    let raw_bytes = n * 8;
    if n < 16 {
        for &x in vals {
            out.extend_from_slice(&x.to_le_bytes());
        }
        return ENC_RAW;
    }

    // Check if any row is null; if so, normalize null slots to `prev_valid` (or `first_valid`)
    // so null placeholders (`0`) do not break monotonicity, RLE runs, or FOR bounds.
    let nw = n.div_ceil(64);
    let has_nulls = if validity.len() >= nw {
        let last_mask = if (n & 63) == 0 {
            u64::MAX
        } else {
            (1u64 << (n & 63)) - 1
        };
        validity
            .iter()
            .take(nw)
            .enumerate()
            .any(|(wi, &w)| w != if wi + 1 == nw { last_mask } else { u64::MAX })
    } else {
        false
    };
    let norm_buf: Vec<u64>;
    let src: &[u64] = if has_nulls {
        let mut first_valid = 0u64;
        for (r, &v) in vals.iter().enumerate() {
            if ((validity[r >> 6] >> (r & 63)) & 1) != 0 {
                first_valid = v;
                break;
            }
        }
        let mut cur = first_valid;
        norm_buf = vals
            .iter()
            .enumerate()
            .map(|(r, &v)| {
                if ((validity[r >> 6] >> (r & 63)) & 1) != 0 {
                    cur = v;
                    v
                } else {
                    cur
                }
            })
            .collect();
        &norm_buf
    } else {
        vals
    };

    let mut runs = 1usize;
    let is_f64 = kind_tag == 2;
    let is_i64 = kind_tag == 1;
    let mut mono = !is_f64;
    let mut min_d = u64::MAX;
    let mut max_d = 0u64;
    let mut min_u = src[0];
    let mut max_u = src[0];
    let mut min_i = src[0] as i64;
    let mut max_i = src[0] as i64;

    for w in src.windows(2) {
        let (a, b) = (w[0], w[1]);
        if a != b {
            runs += 1;
        }
        if !is_f64 {
            if is_i64 {
                let (ai, bi) = (a as i64, b as i64);
                min_i = min_i.min(bi);
                max_i = max_i.max(bi);
                if mono {
                    if bi >= ai {
                        let d = (bi as i128 - ai as i128) as u64;
                        min_d = min_d.min(d);
                        max_d = max_d.max(d);
                    } else {
                        mono = false;
                    }
                }
            } else {
                min_u = min_u.min(b);
                max_u = max_u.max(b);
                if mono {
                    if b >= a {
                        let d = b - a;
                        min_d = min_d.min(d);
                        max_d = max_d.max(d);
                    } else {
                        mono = false;
                    }
                }
            }
        }
    }

    let mut best_tag = ENC_RAW;
    let mut best_bytes = raw_bytes;

    let rle_bytes = 4 + runs * 12;
    if rle_bytes < best_bytes {
        best_bytes = rle_bytes;
        best_tag = ENC_RLE;
    }

    let mut delta_bw = 0u8;
    if mono && max_d <= i64::MAX as u64 {
        let span = max_d - min_d;
        let bw_d = if span == 0 {
            0u8
        } else {
            64 - span.leading_zeros() as u8
        };
        if bw_d <= 32 {
            let d_bytes = 17 + ((n - 1) * usize::from(bw_d)).div_ceil(8);
            if d_bytes < best_bytes {
                best_bytes = d_bytes;
                best_tag = ENC_DELTA_PACKED;
                delta_bw = bw_d;
            }
        }
    }

    // For single-run constant columns (`runs == 1`), keep `ENC_RLE` (single memset decode, 16 B).
    let (for_base, for_bw) = if !is_f64 && runs > 1 {
        let (base, range) = if is_i64 {
            let r = (max_i as i128 - min_i as i128) as u64;
            (min_i as u64, r)
        } else {
            (min_u, max_u - min_u)
        };
        let bw = if range == 0 {
            0u8
        } else {
            64 - range.leading_zeros() as u8
        };
        if bw <= 48 {
            let f_bytes = 9 + (n * usize::from(bw)).div_ceil(8);
            if f_bytes < best_bytes {
                best_bytes = f_bytes;
                best_tag = ENC_FOR_PACKED;
            }
        }
        (base, bw)
    } else {
        (0u64, 64u8)
    };

    let mut dict_buf = Vec::new();
    if n >= 64 && runs > 1 && try_encode_int_dict(src, &mut dict_buf) && dict_buf.len() < best_bytes
    {
        out.extend_from_slice(&dict_buf);
        return ENC_INT_DICT;
    }

    match best_tag {
        ENC_RLE => {
            out.extend_from_slice(&(runs as u32).to_le_bytes());
            let (mut cur, mut len) = (src[0], 1u32);
            for &v in &src[1..] {
                if v == cur {
                    len += 1;
                } else {
                    out.extend_from_slice(&len.to_le_bytes());
                    out.extend_from_slice(&cur.to_le_bytes());
                    cur = v;
                    len = 1;
                }
            }
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(&cur.to_le_bytes());
            ENC_RLE
        }
        ENC_DELTA_PACKED => {
            out.extend_from_slice(&src[0].to_le_bytes());
            out.extend_from_slice(&(min_d as i64).to_le_bytes());
            out.push(delta_bw);
            if delta_bw > 0 {
                let deltas: Vec<u64> = if is_i64 {
                    src.windows(2)
                        .map(|w| ((w[1] as i64 as i128 - w[0] as i64 as i128) as u64) - min_d)
                        .collect()
                } else {
                    src.windows(2).map(|w| (w[1] - w[0]) - min_d).collect()
                };
                pack_bits(&deltas, delta_bw, out);
            }
            ENC_DELTA_PACKED
        }
        ENC_FOR_PACKED => {
            out.extend_from_slice(&for_base.to_le_bytes());
            out.push(for_bw);
            let shifted: Vec<u64> = src.iter().map(|&v| v.wrapping_sub(for_base)).collect();
            pack_bits(&shifted, for_bw, out);
            ENC_FOR_PACKED
        }
        _ => {
            for &x in src {
                out.extend_from_slice(&x.to_le_bytes());
            }
            ENC_RAW
        }
    }
}

fn decode_u64_words(cur: &mut Cursor<'_>, n: usize, enc: u8) -> Result<Vec<u64>, &'static str> {
    if n > MAX_STRIPE_ROWS {
        return Err("stripe row_count exceeds maximum");
    }
    let m = "encoded numeric column truncated";
    match enc {
        ENC_RAW => {
            let need = n.checked_mul(8).ok_or("raw column size overflow")?;
            let bytes = cur.take(need, m)?;
            Ok(bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&c| u64::from_le_bytes(c))
                .collect())
        }
        ENC_FOR_PACKED => {
            let base = cur.u64(m)?;
            let bw = cur.u8(m)?;
            if bw == 0 {
                return Ok(vec![base; n]);
            }
            let mut offs = Vec::new();
            unpack_bits(cur, n, bw, &mut offs)?;
            for x in &mut offs {
                *x = base.wrapping_add(*x);
            }
            Ok(offs)
        }
        ENC_DELTA_PACKED => {
            if n == 0 {
                return Ok(Vec::new());
            }
            let first = cur.u64(m)?;
            let min_d = cur.u64(m)? as i64;
            let bw = cur.u8(m)?;
            let mut deltas = Vec::new();
            unpack_bits(cur, n - 1, bw, &mut deltas)?;
            let mut out = Vec::with_capacity(n);
            out.push(first);
            let mut acc = first;
            for d in deltas {
                acc = acc.wrapping_add((min_d as i128 + d as i128) as i64 as u64);
                out.push(acc);
            }
            Ok(out)
        }
        ENC_RLE => {
            let nruns = cur.u32(m)? as usize;
            let min_bytes = nruns.checked_mul(12).ok_or("rle count overflow")?;
            if cur.0.len() < min_bytes {
                return Err(m);
            }
            let mut out = Vec::with_capacity(n.min(nruns.saturating_mul(64)));
            for _ in 0..nruns {
                let len = cur.u32(m)? as usize;
                let val = cur.u64(m)?;
                let new_len = out.len().checked_add(len).ok_or("rle run overflow")?;
                if new_len > n {
                    return Err("rle run exceeds row_count");
                }
                out.resize(new_len, val);
            }
            if out.len() != n {
                return Err("rle row count mismatch");
            }
            Ok(out)
        }
        ENC_INT_DICT => {
            let dlen = cur.u16(m)? as usize;
            let dict_bytes = dlen.checked_mul(8).ok_or("int_dict size overflow")?;
            let raw_dict = cur.take(dict_bytes, m)?;
            let dict: Vec<u64> = raw_dict
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&c| u64::from_le_bytes(c))
                .collect();
            let bw = cur.u8(m)?;
            let mut codes = Vec::new();
            unpack_bits(cur, n, bw, &mut codes)?;
            let mut out = Vec::with_capacity(n);
            for c in codes {
                out.push(*dict.get(c as usize).ok_or("int_dict code out of bounds")?);
            }
            Ok(out)
        }
        _ => Err("unknown column encoding tag"),
    }
}

pub(crate) enum SparseU64Reader<'a> {
    Raw(&'a [u8]),
    For {
        base: u64,
        bw: u8,
        payload: &'a [u8],
    },
    ConstDelta {
        first: u64,
        step: u64,
    },
    ConstRle(u64),
    IntDict {
        dict: Vec<u64>,
        bw: u8,
        payload: &'a [u8],
    },
}

impl<'a> SparseU64Reader<'a> {
    #[inline(always)]
    fn packed_bytes_for(n: usize, bw: u8) -> Option<usize> {
        let bits = u64::try_from(n).ok()?.checked_mul(u64::from(bw))?;
        usize::try_from(bits.div_ceil(8)).ok()
    }

    pub(crate) fn try_parse(blob: &'a [u8], n: usize, tag: u8) -> Option<Self> {
        if n > MAX_STRIPE_ROWS {
            return None;
        }
        match tag {
            ENC_RAW => (blob.len() >= n.checked_mul(8)?).then_some(Self::Raw(blob)),
            ENC_FOR_PACKED => {
                if blob.len() < 9 {
                    return None;
                }
                let base = u64::from_le_bytes(blob[..8].try_into().unwrap());
                let bw = blob[8];
                if bw > 48 {
                    return None;
                }
                let need = Self::packed_bytes_for(n, bw)?;
                let payload = &blob[9..];
                (payload.len() >= need).then_some(Self::For { base, bw, payload })
            }
            ENC_DELTA_PACKED => {
                if blob.len() < 17 {
                    return None;
                }
                let first = u64::from_le_bytes(blob[..8].try_into().unwrap());
                let step = i64::from_le_bytes(blob[8..16].try_into().unwrap()) as u64;
                let bw = blob[16];
                (bw == 0).then_some(Self::ConstDelta { first, step })
            }
            ENC_RLE => {
                if blob.len() < 16 {
                    return None;
                }
                let nruns = u32::from_le_bytes(blob[..4].try_into().unwrap());
                let len = u32::from_le_bytes(blob[4..8].try_into().unwrap()) as usize;
                let val = u64::from_le_bytes(blob[8..16].try_into().unwrap());
                (nruns == 1 && len == n).then_some(Self::ConstRle(val))
            }
            ENC_INT_DICT => {
                if blob.len() < 3 {
                    return None;
                }
                let dlen = u16::from_le_bytes(blob[..2].try_into().unwrap()) as usize;
                let dict_end = 2usize.checked_add(dlen.checked_mul(8)?)?;
                if dlen == 0 || blob.len() < dict_end + 1 {
                    return None;
                }
                let dict: Vec<u64> = blob[2..dict_end]
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|&c| u64::from_le_bytes(c))
                    .collect();
                let bw = blob[dict_end];
                if bw > 8 {
                    return None;
                }
                let payload = &blob[dict_end + 1..];
                let need = Self::packed_bytes_for(n, bw)?;
                (payload.len() >= need).then_some(Self::IntDict { dict, bw, payload })
            }
            _ => None,
        }
    }

    #[inline(always)]
    pub(crate) fn get(&self, row: usize) -> u64 {
        match self {
            Self::Raw(b) => unsafe {
                u64::from_le((b.as_ptr().add(row * 8) as *const u64).read_unaligned())
            },
            Self::For { base, bw, payload } => {
                let bw = *bw;
                if bw == 0 {
                    return *base;
                }
                let bit_off = row * (bw as usize);
                let byte_off = bit_off >> 3;
                let shift = bit_off & 7;
                let mask = !0u64 >> (64 - bw);
                let raw = if byte_off + 8 <= payload.len() {
                    unsafe {
                        u64::from_le(
                            (payload.as_ptr().add(byte_off) as *const u64).read_unaligned(),
                        )
                    }
                } else {
                    let mut tmp = [0u8; 8];
                    let rem = payload.len() - byte_off;
                    tmp[..rem].copy_from_slice(&payload[byte_off..]);
                    u64::from_le_bytes(tmp)
                };
                base.wrapping_add((raw >> shift) & mask)
            }
            Self::ConstDelta { first, step } => {
                first.wrapping_add((row as u64).wrapping_mul(*step))
            }
            Self::ConstRle(v) => *v,
            Self::IntDict { dict, bw, payload } => {
                let bw = *bw;
                if bw == 0 {
                    return dict[0];
                }
                let bit_off = row * (bw as usize);
                let byte_off = bit_off >> 3;
                let shift = bit_off & 7;
                let w = if byte_off + 1 < payload.len() {
                    u16::from_le_bytes([payload[byte_off], payload[byte_off + 1]]) as usize
                } else {
                    payload[byte_off] as usize
                };
                let idx = (w >> shift) & ((1usize << bw) - 1);
                dict.get(idx).copied().unwrap_or(0)
            }
        }
    }
}

pub(crate) fn encode_column_data(
    data: &ColumnData,
    row_count: u32,
    val: &[u64],
    out: &mut Vec<u8>,
) -> (u8, u8) {
    let n = row_count as usize;
    match data {
        ColumnData::U64(v) => (8, encode_u64_words(&v[..n], val, 0, out)),
        ColumnData::I64(v) => {
            let s = &v[..n];
            let u = unsafe { core::slice::from_raw_parts(s.as_ptr() as *const u64, s.len()) };
            (8, encode_u64_words(u, val, 1, out))
        }
        ColumnData::F64(v) => {
            let s = &v[..n];
            let u = unsafe { core::slice::from_raw_parts(s.as_ptr() as *const u64, s.len()) };
            (8, encode_u64_words(u, val, 2, out))
        }
        ColumnData::Bool(words) => {
            for &w in words.iter().take(n.div_ceil(64)) {
                out.extend_from_slice(&w.to_le_bytes());
            }
            (1, ENC_RAW)
        }
        ColumnData::DictStr { codes, dict, .. } => {
            let w = if dict.len() <= 2 {
                let base = out.len();
                out.resize(base + n.div_ceil(64) * 8, 0);
                for r in 0..n {
                    if (codes.get_u16(r) & 1) != 0 {
                        out[base + (r >> 6) * 8 + ((r & 63) >> 3)] |= 1u8 << (r & 7);
                    }
                }
                DICT_WIDTH_1BIT
            } else if dict.len() <= 4 {
                let base = out.len();
                out.resize(base + n.div_ceil(4), 0);
                for r in 0..n {
                    out[base + (r >> 2)] |= ((codes.get_u16(r) as u8) & 3) << (2 * (r & 3));
                }
                DICT_WIDTH_2BIT
            } else if dict.len() <= 16 {
                let base = out.len();
                out.resize(base + n.div_ceil(2), 0);
                for r in 0..n {
                    out[base + (r >> 1)] |= ((codes.get_u16(r) as u8) & 0xF) << (4 * (r & 1));
                }
                DICT_WIDTH_4BIT
            } else if dict.len() <= 256 {
                for r in 0..n {
                    out.push(codes.get_u16(r) as u8);
                }
                1
            } else {
                for r in 0..n {
                    out.extend_from_slice(&codes.get_u16(r).to_le_bytes());
                }
                2
            };
            (w, ENC_RAW)
        }
        ColumnData::RawStr { spans, bytes } => {
            for &(s, e) in spans.iter().take(n) {
                out.extend_from_slice(&s.to_le_bytes());
                out.extend_from_slice(&e.to_le_bytes());
            }
            out.extend_from_slice(bytes);
            (4, ENC_RAW)
        }
    }
}

use crate::byte_scan::ByteCursor as Cursor;

macro_rules! put_le { ($out:expr, $($val:expr),+ $(,)?) => {{ $( $out.extend_from_slice(&$val.to_le_bytes()); )+ }}; }
fn push_str(out: &mut Vec<u8>, s: &str) {
    put_le!(out, s.len() as u32);
    out.extend_from_slice(s.as_bytes());
}
fn encode_words8(w: Option<&[u64; 8]>, out: &mut Vec<u8>) {
    match w {
        Some(w) => {
            out.push(1);
            w.iter().for_each(|&x| put_le!(out, x));
        }
        None => out.push(0),
    }
}
fn decode_words8(
    cur: &mut Cursor<'_>,
    msg: &'static str,
) -> Result<Option<[u64; 8]>, &'static str> {
    if cur.u8(msg)? == 0 {
        return Ok(None);
    }
    let mut w = [0u64; 8];
    for slot in &mut w {
        *slot = cur.u64(msg)?;
    }
    Ok(Some(w))
}
fn encode_sig(sig: Option<JsonSig512>, out: &mut Vec<u8>) {
    encode_words8(sig.map(|s| s.into_words()).as_ref(), out);
}
fn decode_sig(cur: &mut Cursor<'_>, msg: &'static str) -> Result<Option<JsonSig512>, &'static str> {
    Ok(decode_words8(cur, msg)?.map(JsonSig512::from_words))
}

fn encode_zone_map(zm: &ZoneMap, out: &mut Vec<u8>) {
    match zm {
        ZoneMap::U64 {
            min,
            max,
            null_count,
            sum_hint,
            bloom512,
        } => {
            out.push(0);
            put_le!(out, min, max, null_count, sum_hint);
            encode_words8(bloom512.as_ref(), out);
        }
        ZoneMap::I64 {
            min,
            max,
            null_count,
            sum_hint,
            bloom512,
        } => {
            out.push(1);
            put_le!(out, min, max, null_count, sum_hint);
            encode_words8(bloom512.as_ref(), out);
        }
        ZoneMap::F64 {
            min,
            max,
            null_count,
            has_nan,
            sum_hint,
        } => {
            out.push(2);
            put_le!(out, min.to_bits(), max.to_bits(), null_count);
            out.push(u8::from(*has_nan));
            put_le!(out, sum_hint.unwrap_or(0.0).to_bits());
        }
        ZoneMap::Bool {
            true_count,
            false_count,
            null_count,
        } => {
            out.push(3);
            put_le!(out, true_count, false_count, null_count);
        }
        ZoneMap::DictStr {
            dict,
            present_mask,
            null_count,
            sig512,
        } => {
            out.push(4);
            put_le!(out, dict.len() as u32);
            for s in dict {
                push_str(out, s);
            }
            put_le!(out, present_mask.len() as u32);
            for &w in present_mask {
                put_le!(out, w);
            }
            put_le!(out, null_count);
            encode_sig(*sig512, out);
        }
        ZoneMap::RawStr {
            min_len,
            max_len,
            null_count,
            sig512,
        } => {
            out.push(5);
            put_le!(out, min_len, max_len, null_count);
            encode_sig(*sig512, out);
        }
    }
}

fn decode_zone_map(cur: &mut Cursor<'_>, v1: bool) -> Result<ZoneMap, &'static str> {
    let m = "zone map truncated";
    match cur.u8(m)? {
        0 => Ok(ZoneMap::U64 {
            min: cur.u64(m)?,
            max: cur.u64(m)?,
            null_count: cur.u32(m)?,
            sum_hint: cur.u128(m)?,
            bloom512: if v1 { None } else { decode_words8(cur, m)? },
        }),
        1 => Ok(ZoneMap::I64 {
            min: cur.u64(m)? as i64,
            max: cur.u64(m)? as i64,
            null_count: cur.u32(m)?,
            sum_hint: cur.u128(m)? as i128,
            bloom512: if v1 { None } else { decode_words8(cur, m)? },
        }),
        2 => Ok(ZoneMap::F64 {
            min: f64::from_bits(cur.u64(m)?),
            max: f64::from_bits(cur.u64(m)?),
            null_count: cur.u32(m)?,
            has_nan: cur.u8(m)? != 0,
            sum_hint: if v1 {
                None
            } else {
                Some(f64::from_bits(cur.u64(m)?))
            },
        }),
        3 => Ok(ZoneMap::Bool {
            true_count: cur.u32(m)?,
            false_count: cur.u32(m)?,
            null_count: cur.u32(m)?,
        }),
        4 => {
            let dlen = cur.u32(m)? as usize;
            if dlen > MAX_STRIPE_ROWS || cur.0.len() < dlen.saturating_mul(4) {
                return Err(m);
            }
            let mut dict = Vec::with_capacity(dlen);
            for _ in 0..dlen {
                dict.push(cur.str(m)?);
            }
            let mlen = cur.u32(m)? as usize;
            if mlen < dlen.div_ceil(64) || cur.0.len() < mlen.saturating_mul(8) {
                return Err(m);
            }
            let mut present_mask = Vec::with_capacity(mlen);
            for _ in 0..mlen {
                present_mask.push(cur.u64(m)?);
            }
            let null_count = cur.u32(m)?;
            let sig512 = if v1 { None } else { decode_sig(cur, m)? };
            Ok(ZoneMap::DictStr {
                dict,
                present_mask,
                null_count,
                sig512,
            })
        }
        5 => Ok(ZoneMap::RawStr {
            min_len: cur.u32(m)?,
            max_len: cur.u32(m)?,
            null_count: cur.u32(m)?,
            sig512: decode_sig(cur, m)?,
        }),
        _ => Err("unknown zone map tag"),
    }
}

fn encode_col_desc(c: &ColumnDescriptor, out: &mut Vec<u8>) {
    push_str(out, &c.pointer);
    out.push(c.kind as u8);
    put_le!(
        out,
        c.data_offset,
        c.data_len,
        c.data_crc32,
        c.validity_offset,
        c.validity_len
    );
    out.push(c.dict_width);
    out.push(c.encoding_tag);
    encode_zone_map(&c.zone_map, out);
}

fn decode_col_desc(cur: &mut Cursor<'_>, v1: bool) -> Result<ColumnDescriptor, &'static str> {
    let m = "column descriptor truncated";
    let pointer = cur.str(m)?;
    let kind = [
        ColKind::U64,
        ColKind::I64,
        ColKind::F64,
        ColKind::Bool,
        ColKind::DictStr,
        ColKind::RawStr,
    ]
    .get(cur.u8(m)? as usize)
    .copied()
    .ok_or("invalid col kind")?;
    let data_offset = cur.u64(m)?;
    let data_len = cur.u64(m)?;
    let data_crc32 = cur.u32(m)?;
    let validity_offset = cur.u64(m)?;
    let validity_len = cur.u64(m)?;
    let dict_width = cur.u8(m)?;
    let encoding_tag = if v1 { ENC_RAW } else { cur.u8(m)? };
    Ok(ColumnDescriptor {
        pointer,
        kind,
        data_offset,
        data_len,
        data_crc32,
        validity_offset,
        validity_len,
        dict_width,
        encoding_tag,
        zone_map: decode_zone_map(cur, v1)?,
    })
}

fn encode_residual_desc(r: &ResidualDescriptor, out: &mut Vec<u8>) {
    put_le!(
        out,
        r.data_offset,
        r.data_len,
        r.data_crc32,
        r.non_empty_count
    );
    encode_sig(r.sig512, out);
}

fn decode_residual_desc(cur: &mut Cursor<'_>) -> Result<ResidualDescriptor, &'static str> {
    let m = "residual descriptor truncated";
    Ok(ResidualDescriptor {
        data_offset: cur.u64(m)?,
        data_len: cur.u64(m)?,
        data_crc32: cur.u32(m)?,
        non_empty_count: cur.u32(m)?,
        sig512: decode_sig(cur, m)?,
    })
}

fn encode_footer(f: &StripeFooter, out: &mut Vec<u8>) {
    put_le!(
        out,
        f.stripe_id,
        f.row_count,
        f.raw_bytes,
        f.columns.len() as u32
    );
    for c in &f.columns {
        encode_col_desc(c, out);
    }
    encode_residual_desc(&f.residual, out);
}

fn decode_footer_slice(b: &[u8], v1: bool) -> Result<StripeFooter, &'static str> {
    let (mut cur, m) = (Cursor(b), "stripe footer truncated");
    let (stripe_id, row_count, raw_bytes, n_cols) =
        (cur.u32(m)?, cur.u32(m)?, cur.u64(m)?, cur.u32(m)? as usize);
    if (row_count as usize) > MAX_STRIPE_ROWS || cur.0.len() < n_cols.saturating_mul(32) {
        return Err(m);
    }
    let mut columns = Vec::with_capacity(n_cols);
    for _ in 0..n_cols {
        columns.push(decode_col_desc(&mut cur, v1)?);
    }
    Ok(StripeFooter {
        stripe_id,
        row_count,
        raw_bytes,
        columns,
        residual: decode_residual_desc(&mut cur)?,
    })
}

impl StripeCatalog {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(64 + self.stripes.len() * 256);
        out.extend_from_slice(CATALOG_MAGIC);
        put_le!(out, FORMAT_VERSION, self.stripes.len() as u32);
        for s in &self.stripes {
            put_le!(out, s.stripe_id);
            push_str(&mut out, &s.filename);
            put_le!(
                out,
                s.row_count,
                s.raw_bytes,
                s.raw_offset,
                s.raw_len,
                s.columns.len() as u32
            );
            for c in &s.columns {
                encode_col_desc(c, &mut out);
            }
            match &s.residual {
                Some(r) => {
                    out.push(1);
                    encode_residual_desc(r, &mut out);
                }
                None => out.push(0),
            }
        }
        let crc = crc32_ieee(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        out
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, &'static str> {
        if bytes.len() < 20 {
            return Err("catalog truncated");
        }
        let (body, tail) = bytes.split_at(bytes.len() - 4);
        if crc32_ieee(body) != u32::from_le_bytes(tail.try_into().unwrap()) {
            return Err("catalog crc32 mismatch");
        }
        let (mut cur, m) = (Cursor(body), "catalog truncated");
        let magic = cur.take(8, m)?;
        let v1 = if magic == CATALOG_MAGIC {
            false
        } else if magic == CATALOG_MAGIC_V1 {
            true
        } else {
            return Err("invalid catalog magic");
        };
        let ver = cur.u32(m)?;
        if (v1 && ver != FORMAT_VERSION_V1) || (!v1 && ver != FORMAT_VERSION) {
            return Err("unsupported catalog version");
        }
        let n_stripes = cur.u32(m)? as usize;
        if cur.0.len() < n_stripes.saturating_mul(24) {
            return Err(m);
        }
        let mut stripes = Vec::with_capacity(n_stripes);
        for _ in 0..n_stripes {
            let (stripe_id, filename, row_count, raw_bytes, raw_offset, raw_len, n_cols) = (
                cur.u32(m)?,
                cur.str(m)?,
                cur.u32(m)?,
                cur.u64(m)?,
                cur.u64(m)?,
                cur.u64(m)?,
                cur.u32(m)? as usize,
            );
            if (row_count as usize) > MAX_STRIPE_ROWS || cur.0.len() < n_cols.saturating_mul(32) {
                return Err(m);
            }
            let mut columns = Vec::with_capacity(n_cols);
            for _ in 0..n_cols {
                columns.push(decode_col_desc(&mut cur, v1)?);
            }
            let residual = if cur.u8(m)? != 0 {
                Some(decode_residual_desc(&mut cur)?)
            } else {
                None
            };
            stripes.push(StripeCatalogEntry {
                stripe_id,
                filename,
                row_count,
                raw_bytes,
                raw_offset,
                raw_len,
                columns,
                residual,
            });
        }
        Ok(Self { stripes })
    }
}
