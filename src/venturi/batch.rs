// SPDX-License-Identifier: AGPL-3.0-only

//! L1/L2-resident Structure-of-Arrays (`ColumnBatch`) and branchless SIMD filters.
use super::plan::{ColKind, ProjectionPlan};
use crate::tesla::JsonMask;
use std::collections::HashMap;
use std::string::String;
use std::vec::Vec;

/// Default batch row count sized so 4 active 8-byte columns fit in ~66.5 KiB (L1/L2 hot).
pub const DEFAULT_BATCH_ROWS: usize = 2048;

const DICT_MAX: usize = u16::MAX as usize;
const FREE_SLOT: u32 = u32::MAX;

#[inline(always)]
fn tail_mask(len: usize) -> u64 {
    let rem = len & 63;
    if rem == 0 {
        u64::MAX
    } else {
        (1u64 << rem) - 1
    }
}

#[inline(always)]
fn hash_str(s: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in s {
        h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
    }
    h ^ (h >> 32)
}

/// Per-column inline 1-slot `DictStr` cache avoiding repeated string-table hashing on hot streaks.
#[derive(Clone, Copy)]
pub(crate) struct DictL1Slot {
    pub(crate) last_buf: [u8; 32],
    pub(crate) last_len: u8,
    pub(crate) last_code: u16,
    pub(crate) valid: bool,
}

impl DictL1Slot {
    #[inline]
    pub(crate) fn new() -> Self {
        Self {
            last_buf: [0u8; 32],
            last_len: 0,
            last_code: 0,
            valid: false,
        }
    }
}

#[inline(always)]
fn slice_contains_fast(hay: &[u8], needle: &[u8], n0: u8) -> bool {
    let nlen = needle.len();
    let mut pos = 0usize;
    while pos + nlen <= hay.len() {
        let Some(rel) = crate::tesla::prefilter::memchr_byte(&hay[pos..hay.len() - nlen + 1], n0)
        else {
            return false;
        };
        let hit = pos + rel;
        if &hay[hit..hit + nlen] == needle {
            return true;
        }
        pos = hit + 1;
    }
    false
}

/// Compact row selection bitmask (`1` bit per row).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SelectionMask {
    pub words: Vec<u64>,
    pub len: usize,
}

impl SelectionMask {
    pub fn all(len: usize) -> Self {
        let mut s = Self::default();
        s.reset_all(len);
        s
    }
    pub fn none(len: usize) -> Self {
        let mut s = Self::default();
        s.reset_none(len);
        s
    }
    pub fn reset_all(&mut self, len: usize) {
        self.words.clear();
        self.words.resize(len.div_ceil(64), u64::MAX);
        self.len = len;
        self.trim_tail();
    }
    pub fn reset_none(&mut self, len: usize) {
        self.words.clear();
        self.words.resize(len.div_ceil(64), 0);
        self.len = len;
    }
    #[inline(always)]
    fn trim_tail(&mut self) {
        if let Some(last) = self.words.last_mut()
            && self.len > 0
        {
            *last &= tail_mask(self.len);
        }
    }
    #[inline(always)]
    pub fn is_set(&self, row: usize) -> bool {
        row < self.len && ((self.words[row >> 6] >> (row & 63)) & 1) != 0
    }
    #[inline(always)]
    pub fn set(&mut self, row: usize) {
        if row < self.len {
            self.words[row >> 6] |= 1u64 << (row & 63);
        }
    }
    #[inline(always)]
    pub fn clear(&mut self, row: usize) {
        if row < self.len {
            self.words[row >> 6] &= !(1u64 << (row & 63));
        }
    }
    #[inline]
    pub fn count_ones(&self) -> usize {
        crate::bpath_prim::csa64_popcnt_words(&self.words) as usize
    }
    #[inline]
    pub fn and_with(&mut self, other: &Self) {
        self.and_words(&other.words);
    }
    #[inline]
    pub fn or_with(&mut self, other: &Self) {
        let n = self.words.len().min(other.words.len());
        for (dst, &src) in self.words[..n].iter_mut().zip(&other.words[..n]) {
            *dst |= src;
        }
        self.trim_tail();
    }
    #[inline]
    pub(crate) fn and_words(&mut self, mask_words: &[u64]) {
        let n = self.words.len().min(mask_words.len());
        for (dst, &src) in self.words[..n].iter_mut().zip(&mask_words[..n]) {
            *dst &= src;
        }
        self.words[n..].fill(0);
    }
    #[inline]
    pub fn iter_selected(&self) -> SelectionIter<'_> {
        SelectionIter {
            words: &self.words,
            word_idx: 0,
            current: self.words.first().copied().unwrap_or(0),
        }
    }

    /// Evaluate a compiled [`crate::bitmask_tape::BitmaskPredicateTape`] branchlessly across
    /// `atoms` (`SelectionMask` per atom slot) into `self` (`512` rows per `[u64; 8]` step,
    /// `64` rows per `u64` tail step).
    pub fn eval_predicate_tape(
        &mut self,
        tape: &crate::bitmask_tape::BitmaskPredicateTape,
        atoms: &[&SelectionMask],
        len: usize,
    ) {
        let n_words = len.div_ceil(64);
        self.words.clear();
        self.words.resize(n_words, 0);
        self.len = len;
        if len == 0 {
            return;
        }
        if let Some(k) = tape.out.is_const() {
            if k {
                self.words.fill(u64::MAX);
                self.trim_tail();
            }
            return;
        }
        let n_vars = tape.vars as usize;
        let need = tape.total_regs().max(1);
        let mut in_512 = vec![[0u64; 8]; n_vars];
        let mut in_64 = vec![0u64; n_vars];
        let mut regs_512 = vec![[0u64; 8]; need];
        let mut regs_64 = vec![0u64; need];

        let mut w = 0usize;
        while w + 8 <= n_words {
            for (i, slot) in in_512.iter_mut().enumerate() {
                if let Some(m) = atoms.get(i) {
                    for (sub, word_slot) in slot.iter_mut().enumerate() {
                        *word_slot = m.words.get(w + sub).copied().unwrap_or(0);
                    }
                } else {
                    *slot = [0u64; 8];
                }
            }
            let out = tape.eval_u64x8_with_scratch(&in_512, &mut regs_512);
            self.words[w..w + 8].copy_from_slice(&out);
            w += 8;
        }
        while w < n_words {
            for (i, slot) in in_64.iter_mut().enumerate() {
                *slot = atoms
                    .get(i)
                    .and_then(|m| m.words.get(w).copied())
                    .unwrap_or(0);
            }
            self.words[w] = tape.eval_u64_with_scratch(&in_64, &mut regs_64);
            w += 1;
        }
        self.trim_tail();
    }

    /// Evaluate `strike_masks` across all rows simultaneously using `bpath-rs v0.5.0`'s vertical
    /// 4-to-3 Carry-Save Adder (`csa64_horizon_sieve_batch`), returning the exact [`SelectionMask`]
    /// of active rows that incur `<= max_violations` strikes (`9` bitwise ops per 4 masks across
    /// 64 rows at a time, zero per-row scalar counters).
    pub fn at_most_violations(
        strike_masks: &[&SelectionMask],
        max_violations: u32,
        active: Option<&SelectionMask>,
    ) -> Self {
        let len = active
            .map(|a| a.len)
            .or_else(|| strike_masks.first().map(|m| m.len))
            .unwrap_or(0);
        if len == 0 {
            return Self::none(0);
        }
        if usize::try_from(max_violations).is_ok_and(|t| strike_masks.len() <= t) {
            return active.cloned().unwrap_or_else(|| Self::all(len));
        }
        let n_words = len.div_ceil(64);
        let tail = tail_mask(len);
        let mut out = Self {
            words: vec![0u64; n_words],
            len,
        };
        const TILE_WORDS: usize = 256;
        let num_rows = strike_masks.len();
        let mut matrix = Vec::with_capacity(num_rows * n_words.min(TILE_WORDS));
        let mut active_tile = [0u64; TILE_WORDS];

        let mut col_base = 0usize;
        while col_base < n_words {
            let tile_w = (n_words - col_base).min(TILE_WORDS);
            for (c, slot) in active_tile[..tile_w].iter_mut().enumerate() {
                let wi = col_base + c;
                let base_w = active.map_or(u64::MAX, |a| a.words.get(wi).copied().unwrap_or(0));
                *slot = if wi + 1 == n_words {
                    base_w & tail
                } else {
                    base_w
                };
            }
            matrix.clear();
            matrix.resize(num_rows * tile_w, 0);
            for (r, sm) in strike_masks.iter().enumerate() {
                let dst_row = &mut matrix[r * tile_w..(r + 1) * tile_w];
                let avail = sm.words.len().saturating_sub(col_base).min(tile_w);
                if avail > 0 {
                    dst_row[..avail].copy_from_slice(&sm.words[col_base..col_base + avail]);
                }
            }
            let _ = crate::bpath_prim::csa64_horizon_sieve_batch(
                &matrix,
                tile_w,
                max_violations,
                &active_tile[..tile_w],
                &mut out.words[col_base..col_base + tile_w],
            );
            col_base += tile_w;
        }
        out.trim_tail();
        out
    }

    /// Multi-predicate quorum filter ("at-least-`min_matches`-of-`M`") across 64 rows per word
    /// via `bpath-rs v0.5.0`'s vertical two's-complement Carry-Save Adder (`csa64_horizon_sieve_batch`).
    ///
    /// Returns the exact [`SelectionMask`] of active rows where at least `min_matches` predicates
    /// in `predicate_masks` have bit `1`.
    pub fn quorum_at_least(
        predicate_masks: &[&SelectionMask],
        min_matches: usize,
        active: Option<&SelectionMask>,
    ) -> Self {
        let len = active
            .map(|a| a.len)
            .or_else(|| predicate_masks.first().map(|m| m.len))
            .unwrap_or(0);
        if len == 0 {
            return Self::none(0);
        }
        if min_matches == 0 {
            return active.cloned().unwrap_or_else(|| Self::all(len));
        }
        let m = predicate_masks.len();
        if min_matches > m {
            return Self::none(len);
        }
        let max_misses = (m - min_matches) as u32;
        let n_words = len.div_ceil(64);
        let tail = tail_mask(len);
        let mut out = Self {
            words: vec![0u64; n_words],
            len,
        };
        const TILE_WORDS: usize = 256;
        let mut miss_matrix = Vec::with_capacity(m * n_words.min(TILE_WORDS));
        let mut active_tile = [0u64; TILE_WORDS];

        let mut col_base = 0usize;
        while col_base < n_words {
            let tile_w = (n_words - col_base).min(TILE_WORDS);
            for (c, slot) in active_tile[..tile_w].iter_mut().enumerate() {
                let wi = col_base + c;
                let base_w = active.map_or(u64::MAX, |a| a.words.get(wi).copied().unwrap_or(0));
                *slot = if wi + 1 == n_words {
                    base_w & tail
                } else {
                    base_w
                };
            }
            miss_matrix.clear();
            miss_matrix.resize(m * tile_w, u64::MAX);
            for (r, pm) in predicate_masks.iter().enumerate() {
                let dst_row = &mut miss_matrix[r * tile_w..(r + 1) * tile_w];
                let avail = pm.words.len().saturating_sub(col_base).min(tile_w);
                for (dst, &src) in dst_row[..avail]
                    .iter_mut()
                    .zip(&pm.words[col_base..col_base + avail])
                {
                    *dst = !src;
                }
            }
            let _ = crate::bpath_prim::csa64_horizon_sieve_batch(
                &miss_matrix,
                tile_w,
                max_misses,
                &active_tile[..tile_w],
                &mut out.words[col_base..col_base + tile_w],
            );
            col_base += tile_w;
        }
        out.trim_tail();
        out
    }
}

/// Ascending iterator over set bits in [`SelectionMask`].
pub struct SelectionIter<'a> {
    words: &'a [u64],
    word_idx: usize,
    current: u64,
}

impl Iterator for SelectionIter<'_> {
    type Item = usize;
    #[inline(always)]
    fn next(&mut self) -> Option<usize> {
        while self.current == 0 {
            self.word_idx += 1;
            self.current = *self.words.get(self.word_idx)?;
        }
        let tz = self.current.trailing_zeros() as usize;
        self.current &= self.current.wrapping_sub(1);
        Some((self.word_idx << 6) + tz)
    }
}

/// Width-adaptive dictionary code array (null slots store `0u8` and rely on `validity` bitmasks).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DictCodes {
    U8(Vec<u8>),
    U16(Vec<u16>),
}

impl Default for DictCodes {
    fn default() -> Self {
        Self::U8(Vec::new())
    }
}

impl DictCodes {
    #[inline]
    pub fn with_capacity(cap: usize) -> Self {
        Self::U8(Vec::with_capacity(cap))
    }
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::U8(v) => v.len(),
            Self::U16(v) => v.len(),
        }
    }
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    #[inline]
    pub fn clear(&mut self) {
        match self {
            Self::U8(v) => v.clear(),
            Self::U16(v) => {
                v.clear();
                *self = Self::U8(Vec::new());
            }
        }
    }
    #[inline]
    pub fn resize_zero(&mut self, len: usize) {
        match self {
            Self::U8(v) if v.len() < len => v.resize(len, 0),
            Self::U16(v) if v.len() < len => v.resize(len, 0),
            _ => {}
        }
    }
    #[inline]
    pub fn push_zero(&mut self) {
        match self {
            Self::U8(v) => v.push(0),
            Self::U16(v) => v.push(0),
        }
    }
    #[inline(always)]
    pub fn get_u16(&self, row: usize) -> u16 {
        match self {
            Self::U8(v) => u16::from(v[row]),
            Self::U16(v) => v[row],
        }
    }
    #[inline(always)]
    pub fn get_usize(&self, row: usize) -> usize {
        self.get_u16(row) as usize
    }
    #[cold]
    #[inline(never)]
    fn widen_and_set(&mut self, row: usize, code: u16) {
        if let Self::U8(v) = self {
            let mut w: Vec<u16> = v.iter().map(|&b| u16::from(b)).collect();
            w[row] = code;
            *self = Self::U16(w);
        }
    }
    #[inline(always)]
    pub fn set(&mut self, row: usize, code: u16) {
        match self {
            Self::U8(v) if code <= u16::from(u8::MAX) => v[row] = code as u8,
            Self::U8(_) => self.widen_and_set(row, code),
            Self::U16(v) => v[row] = code,
        }
    }
    #[inline]
    pub fn push(&mut self, code: u16) {
        match self {
            Self::U8(v) if code <= u16::from(u8::MAX) => v.push(code as u8),
            Self::U8(v) => {
                let mut w: Vec<u16> = v.iter().map(|&b| u16::from(b)).collect();
                w.push(code);
                *self = Self::U16(w);
            }
            Self::U16(v) => v.push(code),
        }
    }
    pub fn approx_cap_bytes(&self) -> usize {
        match self {
            Self::U8(v) => v.capacity(),
            Self::U16(v) => v.capacity() * 2,
        }
    }
}

/// Contiguous typed storage for one column in a [`ColumnBatch`] or [`super::ShreddedStripe`].
#[derive(Clone, Debug)]
pub enum ColumnData {
    U64(Vec<u64>),
    I64(Vec<i64>),
    F64(Vec<f64>),
    Bool(Vec<u64>),
    DictStr {
        codes: DictCodes,
        dict: Vec<String>,
        hash_slots: Vec<u32>,
    },
    RawStr {
        spans: Vec<(u32, u32)>,
        bytes: Vec<u8>,
    },
}

impl ColumnData {
    pub(crate) fn with_capacity(kind: ColKind, cap: usize) -> Self {
        match kind {
            ColKind::U64 => Self::U64(Vec::with_capacity(cap)),
            ColKind::I64 => Self::I64(Vec::with_capacity(cap)),
            ColKind::F64 => Self::F64(Vec::with_capacity(cap)),
            ColKind::Bool => Self::Bool(Vec::with_capacity(cap.div_ceil(64))),
            ColKind::DictStr => Self::DictStr {
                codes: DictCodes::with_capacity(cap),
                dict: Vec::new(),
                hash_slots: Vec::new(),
            },
            ColKind::RawStr => Self::RawStr {
                spans: Vec::with_capacity(cap),
                bytes: Vec::with_capacity(cap.saturating_mul(16)),
            },
        }
    }
    pub(crate) fn kind(&self) -> ColKind {
        match self {
            Self::U64(_) => ColKind::U64,
            Self::I64(_) => ColKind::I64,
            Self::F64(_) => ColKind::F64,
            Self::Bool(_) => ColKind::Bool,
            Self::DictStr { .. } => ColKind::DictStr,
            Self::RawStr { .. } => ColKind::RawStr,
        }
    }
    pub(crate) fn clear(&mut self) {
        match self {
            Self::U64(v) => v.clear(),
            Self::I64(v) => v.clear(),
            Self::F64(v) => v.clear(),
            Self::Bool(v) => v.clear(),
            Self::DictStr {
                codes,
                dict,
                hash_slots,
            } => {
                codes.clear();
                dict.clear();
                hash_slots.clear();
            }
            Self::RawStr { spans, bytes } => {
                spans.clear();
                bytes.clear();
            }
        }
    }
    pub(crate) fn push_default(&mut self, row: usize) {
        match self {
            Self::U64(v) => v.push(0),
            Self::I64(v) => v.push(0),
            Self::F64(v) => v.push(0.0),
            Self::Bool(v) => {
                if (row & 63) == 0 {
                    v.push(0);
                }
            }
            Self::DictStr { codes, .. } => codes.push_zero(),
            Self::RawStr { spans, .. } => spans.push((0, 0)),
        }
    }
    pub(crate) fn approx_cap_bytes(&self) -> usize {
        match self {
            Self::U64(v) => v.capacity() * 8,
            Self::I64(v) => v.capacity() * 8,
            Self::F64(v) => v.capacity() * 8,
            Self::Bool(v) => v.capacity() * 8,
            Self::DictStr { codes, dict, .. } => {
                codes.approx_cap_bytes() + dict.iter().map(|s| s.capacity() + 24).sum::<usize>()
            }
            Self::RawStr { spans, bytes } => spans.capacity() * 8 + bytes.capacity(),
        }
    }
}

#[inline]
pub(crate) fn intern_dict(
    dict: &mut Vec<String>,
    hash_slots: &mut Vec<u32>,
    val: &str,
) -> Option<u16> {
    if dict.len() <= 8 && hash_slots.is_empty() {
        let vb = val.as_bytes();
        for (pos, d) in dict.iter().enumerate() {
            if d.len() == vb.len() && d.as_bytes() == vb {
                return Some(pos as u16);
            }
        }
        if dict.len() >= DICT_MAX {
            return None;
        }
        let code = dict.len() as u16;
        dict.push(String::from(val));
        if dict.len() > 8 {
            rehash_dict(dict, hash_slots, 32);
        }
        return Some(code);
    }
    if dict.len().saturating_mul(2) >= hash_slots.len() {
        rehash_dict(
            dict,
            hash_slots,
            (hash_slots.len().max(16) * 2).next_power_of_two(),
        );
    }
    let mask = hash_slots.len() - 1;
    let mut slot = (hash_str(val.as_bytes()) as usize) & mask;
    loop {
        let entry = hash_slots[slot];
        if entry == FREE_SLOT {
            if dict.len() >= DICT_MAX {
                return None;
            }
            let code = dict.len() as u16;
            dict.push(String::from(val));
            hash_slots[slot] = u32::from(code);
            return Some(code);
        }
        if dict[entry as usize] == val {
            return Some(entry as u16);
        }
        slot = (slot + 1) & mask;
    }
}

fn rehash_dict(dict: &[String], hash_slots: &mut Vec<u32>, cap: usize) {
    hash_slots.clear();
    hash_slots.resize(cap, FREE_SLOT);
    let mask = cap - 1;
    for (idx, s) in dict.iter().enumerate() {
        let mut slot = (hash_str(s.as_bytes()) as usize) & mask;
        while hash_slots[slot] != FREE_SLOT {
            slot = (slot + 1) & mask;
        }
        hash_slots[slot] = idx as u32;
    }
}

macro_rules! def_batch_setters {
    ($($fn_name:ident ($ty:ty, $var:ident)),+ $(,)?) => {$(
        #[inline]
        pub fn $fn_name(&mut self, col: usize, row: usize, val: $ty) {
            if let ColumnData::$var(v) = &mut self.cols[col] { v[row] = val; self.mark_valid(col, row); }
        }
    )+};
}
macro_rules! def_batch_sum_int {
    ($fn_name:ident, $ty:ty, $var:ident, $alt:ident, $s512:ident, $s256:ident, $zero:expr, $add:expr, $cast:expr) => {
        pub fn $fn_name(&self, col: usize, sel: &SelectionMask) -> $ty {
            if let ColumnData::$var(vals) = &self.cols[col] {
                let (vals, valid) = (&vals[..self.len], &self.validity[col]);
                return crate::dispatch_arch! {
                    avx512f(vals.len() >= 8 && crate::detect::bmi2_popcnt()) => unsafe { $s512(vals, valid, sel) },
                    avx2(vals.len() >= 4 && crate::detect::bmi2_popcnt()) => unsafe { $s256(vals, valid, sel) },
                    scalar => scalar_sum_int(vals, valid, sel, $zero, $add),
                };
            }
            let mut acc = $zero;
            if let ColumnData::$alt(vals) = &self.cols[col] {
                self.for_each_sel(col, vals, sel, |v| {
                    if let Some(x) = $cast(v) {
                        acc = acc.wrapping_add(x);
                    }
                });
            }
            acc
        }
    };
}
macro_rules! def_batch_minmax_int {
    ($fn_name:ident, $ty:ty, $var:ident, $alt:ident, $lo0:expr, $hi0:expr, $s512:ident) => {
        pub fn $fn_name(&self, col: usize, sel: &SelectionMask) -> Option<($ty, $ty)> {
            if let ColumnData::$var(vals) = &self.cols[col] {
                let (vals, valid) = (&vals[..self.len], &self.validity[col]);
                return crate::dispatch_arch! {
                    avx512f(vals.len() >= 8 && crate::detect::bmi2_popcnt()) => unsafe { $s512(vals, valid, sel) },
                    scalar => scalar_minmax_ord(vals, valid, sel),
                };
            }
            let (mut lo, mut hi, mut any) = ($lo0, $hi0, false);
            if let ColumnData::$alt(vals) = &self.cols[col] {
                self.for_each_sel(col, vals, sel, |raw| {
                    if let Ok(v) = <$ty>::try_from(raw) {
                        lo = lo.min(v);
                        hi = hi.max(v);
                        any = true;
                    }
                });
            }
            any.then_some((lo, hi))
        }
    };
}
macro_rules! def_filter_cmp_ops {
    ($($fn_name:ident ($ty:ty, $slice:ident, $op:ident, $s512:ident, $s256:ident, $fb:ident) : $e:expr),+ $(,)?) => {$(
        pub fn $fn_name(&self, col: usize, t: $ty, sel: &mut SelectionMask) {
            if let Some(vals) = self.$slice(col) {
                let valid = &self.validity[col];
                crate::dispatch_arch! {
                    avx512f(vals.len() >= 8 && crate::detect::bmi2_popcnt()) => unsafe { $s512::<$op>(vals, valid, t, sel) },
                    avx2(vals.len() >= 4 && crate::detect::bmi2_popcnt()) => unsafe { $s256::<$op>(vals, valid, t, sel) },
                    scalar => scalar_num_cmp(vals, valid, sel, |v| eval_ord::<$ty, $op>(v, t)),
                }
                return;
            }
            self.$fb(col, sel, $e(t));
        }
    )+};
}

macro_rules! def_filter_between_ops {
    ($($fn_name:ident ($ty:ty, $slice:ident, $s512:ident, $s256:ident, $fb:ident)),+ $(,)?) => {$(
        pub fn $fn_name(&self, col: usize, lo: $ty, hi: $ty, sel: &mut SelectionMask) {
            if let Some(vals) = self.$slice(col) {
                let valid = &self.validity[col];
                crate::dispatch_arch! {
                    avx512f(vals.len() >= 8 && crate::detect::bmi2_popcnt()) => unsafe { $s512(vals, valid, lo, hi, sel) },
                    avx2(vals.len() >= 4 && crate::detect::bmi2_popcnt()) => unsafe { $s256(vals, valid, lo, hi, sel) },
                    scalar => scalar_num_cmp(vals, valid, sel, |v| v >= lo && v <= hi),
                }
                return;
            }
            self.$fb(col, sel, |v| v >= lo && v <= hi);
        }
    )+};
}

/// Columnar Structure-of-Arrays (SoA) batch populated by [`super::project_ndjson`].
#[derive(Clone, Debug, Default)]
pub struct ColumnBatch {
    pub(crate) len: usize,
    pub(crate) cap: usize,
    pub(crate) cols: Vec<ColumnData>,
    pub(crate) validity: Vec<Vec<u64>>,
}

impl ColumnBatch {
    #[inline]
    pub fn empty() -> Self {
        Self::default()
    }

    pub fn with_capacity(plan: &ProjectionPlan, cap: usize) -> Self {
        let cols = plan
            .cols()
            .iter()
            .map(|c| ColumnData::with_capacity(c.kind, cap))
            .collect();
        let validity = (0..plan.len())
            .map(|_| Vec::with_capacity(cap.div_ceil(64)))
            .collect();
        Self {
            len: 0,
            cap: 0,
            cols,
            validity,
        }
    }

    pub fn reconfigure(&mut self, plan: &ProjectionPlan, cap: usize) {
        let same = self.cols.len() == plan.len()
            && self
                .cols
                .iter()
                .zip(plan.cols())
                .all(|(d, c)| d.kind() == c.kind);
        if !same {
            self.cols = plan
                .cols()
                .iter()
                .map(|c| ColumnData::with_capacity(c.kind, cap))
                .collect();
            self.validity.resize_with(plan.len(), Vec::new);
        }
        self.reset_for_reuse(cap);
    }

    pub(crate) fn approx_cap_bytes(&self) -> usize {
        self.cols
            .iter()
            .map(ColumnData::approx_cap_bytes)
            .sum::<usize>()
            + self
                .validity
                .iter()
                .map(|v| v.capacity() * 8)
                .sum::<usize>()
    }

    pub(crate) fn reset_for_reuse(&mut self, cap: usize) {
        self.len = 0;
        self.cap = cap;
        let nw = cap.div_ceil(64);
        for c in &mut self.cols {
            match c {
                ColumnData::U64(v) => {
                    if v.len() < cap {
                        v.resize(cap, 0);
                    }
                }
                ColumnData::I64(v) => {
                    if v.len() < cap {
                        v.resize(cap, 0);
                    }
                }
                ColumnData::F64(v) => {
                    if v.len() < cap {
                        v.resize(cap, 0.0);
                    }
                }
                ColumnData::Bool(v) => {
                    v.clear();
                    v.resize(nw, 0);
                }
                ColumnData::DictStr {
                    codes,
                    dict,
                    hash_slots,
                } => {
                    codes.resize_zero(cap);
                    if dict.len() > 256 {
                        dict.clear();
                        hash_slots.clear();
                    }
                }
                ColumnData::RawStr { spans, bytes } => {
                    if spans.len() < cap {
                        spans.resize(cap, (0, 0));
                    }
                    bytes.clear();
                }
            }
        }
        for v in &mut self.validity {
            v.clear();
            v.resize(nw, 0);
        }
    }

    pub fn clear(&mut self) {
        self.len = 0;
        self.cap = 0;
        for c in &mut self.cols {
            c.clear();
        }
        for v in &mut self.validity {
            v.clear();
        }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len
    }
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    #[inline(always)]
    pub fn col_count(&self) -> usize {
        self.cols.len()
    }

    #[inline(always)]
    pub(crate) fn alloc_prepared_row(&mut self) -> usize {
        let row = self.len;
        if row < self.cap {
            self.len = row + 1;
            row
        } else {
            self.push_empty_row()
        }
    }

    #[inline]
    pub fn push_empty_row(&mut self) -> usize {
        let row = self.len;
        if row < self.cap {
            self.len = row + 1;
            return row;
        }
        let new_word = (row & 63) == 0;
        for (c, v) in self.cols.iter_mut().zip(self.validity.iter_mut()) {
            c.push_default(row);
            if new_word {
                v.push(0);
            }
        }
        self.len = row + 1;
        self.cap = self.len;
        row
    }

    #[inline(always)]
    pub(crate) fn mark_valid(&mut self, col: usize, row: usize) {
        self.validity[col][row >> 6] |= 1u64 << (row & 63);
    }

    #[inline]
    pub(crate) fn clear_row_validity(&mut self, row: usize) {
        let wi = row >> 6;
        let mask = !(1u64 << (row & 63));
        for v in &mut self.validity {
            v[wi] &= mask;
        }
    }

    def_batch_setters!(set_u64(u64, U64), set_i64(i64, I64), set_f64(f64, F64));
    #[inline(always)]
    pub(crate) fn set_bool_unmarked(&mut self, col: usize, row: usize, val: bool) {
        if let ColumnData::Bool(words) = &mut self.cols[col] {
            let bit = 1u64 << (row & 63);
            if val {
                words[row >> 6] |= bit;
            } else {
                words[row >> 6] &= !bit;
            }
        }
    }
    #[inline]
    pub fn set_bool(&mut self, col: usize, row: usize, val: bool) {
        self.set_bool_unmarked(col, row, val);
        if matches!(self.cols[col], ColumnData::Bool(_)) {
            self.mark_valid(col, row);
        }
    }
    #[inline]
    pub fn set_dict_str(&mut self, col: usize, row: usize, val: &str) {
        if let ColumnData::DictStr {
            codes,
            dict,
            hash_slots,
        } = &mut self.cols[col]
            && let Some(code) = intern_dict(dict, hash_slots, val)
        {
            codes.set(row, code);
            self.mark_valid(col, row);
        }
    }
    #[inline(always)]
    pub(crate) fn set_dict_str_l1_unmarked(
        &mut self,
        col: usize,
        row: usize,
        val: &str,
        slot: &mut DictL1Slot,
    ) -> bool {
        if let ColumnData::DictStr {
            codes,
            dict,
            hash_slots,
        } = &mut self.cols[col]
        {
            let vb = val.as_bytes();
            let n = vb.len();
            let code = if slot.valid
                && n == usize::from(slot.last_len)
                && &slot.last_buf[..n] == vb
                && (slot.last_code as usize) < dict.len()
            {
                slot.last_code
            } else if let Some(c) = intern_dict(dict, hash_slots, val) {
                if n <= slot.last_buf.len() {
                    slot.last_buf[..n].copy_from_slice(vb);
                    slot.last_len = n as u8;
                    slot.last_code = c;
                    slot.valid = true;
                } else {
                    slot.valid = false;
                }
                c
            } else {
                return false;
            };
            codes.set(row, code);
            true
        } else {
            false
        }
    }
    #[inline]
    pub(crate) fn set_dict_str_l1(
        &mut self,
        col: usize,
        row: usize,
        val: &str,
        slot: &mut DictL1Slot,
    ) {
        if self.set_dict_str_l1_unmarked(col, row, val, slot) {
            self.mark_valid(col, row);
        }
    }
    #[inline(always)]
    pub(crate) fn set_raw_str_unmarked(&mut self, col: usize, row: usize, val: &[u8]) -> bool {
        if let ColumnData::RawStr { spans, bytes } = &mut self.cols[col] {
            let start = bytes.len() as u32;
            crate::bpath_prim::fast_extend_bytes(bytes, val);
            spans[row] = (start, bytes.len() as u32);
            true
        } else {
            false
        }
    }
    #[inline]
    pub fn set_raw_str(&mut self, col: usize, row: usize, val: &[u8]) {
        if self.set_raw_str_unmarked(col, row, val) {
            self.mark_valid(col, row);
        }
    }

    #[inline(always)]
    pub fn is_valid(&self, col: usize, row: usize) -> bool {
        row < self.len && ((self.validity[col][row >> 6] >> (row & 63)) & 1) != 0
    }
    #[inline]
    pub fn validity_words(&self, col: usize) -> &[u64] {
        &self.validity[col][..self.len.div_ceil(64)]
    }
    #[inline]
    pub fn u64_slice(&self, col: usize) -> Option<&[u64]> {
        match &self.cols[col] {
            ColumnData::U64(v) => Some(&v[..self.len]),
            _ => None,
        }
    }
    #[inline]
    pub fn i64_slice(&self, col: usize) -> Option<&[i64]> {
        match &self.cols[col] {
            ColumnData::I64(v) => Some(&v[..self.len]),
            _ => None,
        }
    }
    #[inline]
    pub fn f64_slice(&self, col: usize) -> Option<&[f64]> {
        match &self.cols[col] {
            ColumnData::F64(v) => Some(&v[..self.len]),
            _ => None,
        }
    }
    #[inline]
    pub fn bool_at(&self, col: usize, row: usize) -> Option<bool> {
        self.is_valid(col, row).then(|| match &self.cols[col] {
            ColumnData::Bool(w) => Some(((w[row >> 6] >> (row & 63)) & 1) != 0),
            _ => None,
        })?
    }
    #[inline]
    pub fn dict_str_at(&self, col: usize, row: usize) -> Option<&str> {
        self.is_valid(col, row).then(|| match &self.cols[col] {
            ColumnData::DictStr { codes, dict, .. } => {
                dict.get(codes.get_usize(row)).map(String::as_str)
            }
            _ => None,
        })?
    }
    #[inline]
    pub fn dict_lookup(&self, col: usize, needle: &str) -> Option<u16> {
        match &self.cols[col] {
            ColumnData::DictStr { dict, .. } => {
                dict.iter().position(|d| d == needle).map(|i| i as u16)
            }
            _ => None,
        }
    }
    #[inline]
    pub fn raw_bytes_at(&self, col: usize, row: usize) -> Option<&[u8]> {
        self.is_valid(col, row).then(|| match &self.cols[col] {
            ColumnData::RawStr { spans, bytes } => {
                let (s, e) = spans[row];
                Some(&bytes[s as usize..e as usize])
            }
            _ => None,
        })?
    }
    #[inline]
    pub fn all_selected(&self) -> SelectionMask {
        SelectionMask::all(self.len)
    }
    #[inline]
    pub fn none_selected(&self) -> SelectionMask {
        SelectionMask::none(self.len)
    }
    pub(crate) fn from_parts(len: usize, cols: Vec<ColumnData>, validity: Vec<Vec<u64>>) -> Self {
        Self {
            len,
            cap: len,
            cols,
            validity,
        }
    }

    #[inline(always)]
    fn scan_word_pred<T: Copy>(
        vals: &[T],
        base: usize,
        mut cur: u64,
        pred: impl Fn(T) -> bool,
    ) -> u64 {
        let mut m = 0u64;
        while cur != 0 {
            let bi = cur.trailing_zeros() as usize;
            cur &= cur.wrapping_sub(1);
            if pred(vals[base + bi]) {
                m |= 1u64 << bi;
            }
        }
        m
    }
    #[inline]
    fn filter_num_with(
        &self,
        col: usize,
        sel: &mut SelectionMask,
        f: impl Fn(&ColumnData, usize, u64) -> u64,
    ) {
        let valid = &self.validity[col];
        let nw = sel.words.len().min(valid.len()).min(self.len.div_ceil(64));
        for (wi, &vw) in valid.iter().enumerate().take(nw) {
            let cur = sel.words[wi] & vw;
            sel.words[wi] = if cur == 0 {
                0
            } else {
                cur & f(&self.cols[col], wi << 6, cur)
            };
        }
    }
    #[inline]
    fn filter_i64_with(&self, col: usize, sel: &mut SelectionMask, pred: impl Fn(i64) -> bool) {
        if !matches!(self.cols[col], ColumnData::I64(_) | ColumnData::U64(_)) {
            return sel.reset_none(self.len);
        }
        self.filter_num_with(col, sel, |cd, base, cur| match cd {
            ColumnData::I64(v) => Self::scan_word_pred(v, base, cur, &pred),
            ColumnData::U64(v) => {
                Self::scan_word_pred(v, base, cur, |x| i64::try_from(x).is_ok_and(&pred))
            }
            _ => 0,
        });
    }
    #[inline]
    fn filter_u64_with(&self, col: usize, sel: &mut SelectionMask, pred: impl Fn(u64) -> bool) {
        if !matches!(self.cols[col], ColumnData::U64(_) | ColumnData::I64(_)) {
            return sel.reset_none(self.len);
        }
        self.filter_num_with(col, sel, |cd, base, cur| match cd {
            ColumnData::U64(v) => Self::scan_word_pred(v, base, cur, &pred),
            ColumnData::I64(v) => {
                Self::scan_word_pred(v, base, cur, |x| u64::try_from(x).is_ok_and(&pred))
            }
            _ => 0,
        });
    }
    #[inline]
    fn filter_f64_with(&self, col: usize, sel: &mut SelectionMask, pred: impl Fn(f64) -> bool) {
        if !matches!(
            self.cols[col],
            ColumnData::F64(_) | ColumnData::I64(_) | ColumnData::U64(_)
        ) {
            return sel.reset_none(self.len);
        }
        self.filter_num_with(col, sel, |cd, base, cur| match cd {
            ColumnData::F64(v) => Self::scan_word_pred(v, base, cur, &pred),
            ColumnData::I64(v) => Self::scan_word_pred(v, base, cur, |x| pred(x as f64)),
            ColumnData::U64(v) => Self::scan_word_pred(v, base, cur, |x| pred(x as f64)),
            _ => 0,
        });
    }

    def_filter_cmp_ops! {
        filter_i64_gt(i64, i64_slice, OP_GT, simd_i64_cmp_avx512, simd_i64_cmp_avx2, filter_i64_with): |t: i64| move |v| v > t,
        filter_i64_ge(i64, i64_slice, OP_GE, simd_i64_cmp_avx512, simd_i64_cmp_avx2, filter_i64_with): |t: i64| move |v| v >= t,
        filter_i64_lt(i64, i64_slice, OP_LT, simd_i64_cmp_avx512, simd_i64_cmp_avx2, filter_i64_with): |t: i64| move |v| v < t,
        filter_i64_le(i64, i64_slice, OP_LE, simd_i64_cmp_avx512, simd_i64_cmp_avx2, filter_i64_with): |t: i64| move |v| v <= t,
        filter_i64_eq(i64, i64_slice, OP_EQ, simd_i64_cmp_avx512, simd_i64_cmp_avx2, filter_i64_with): |t: i64| move |v| v == t,
        filter_i64_ne(i64, i64_slice, OP_NE, simd_i64_cmp_avx512, simd_i64_cmp_avx2, filter_i64_with): |t: i64| move |v| v != t,
        filter_u64_gt(u64, u64_slice, OP_GT, simd_u64_cmp_avx512, simd_u64_cmp_avx2, filter_u64_with): |t: u64| move |v| v > t,
        filter_u64_ge(u64, u64_slice, OP_GE, simd_u64_cmp_avx512, simd_u64_cmp_avx2, filter_u64_with): |t: u64| move |v| v >= t,
        filter_u64_lt(u64, u64_slice, OP_LT, simd_u64_cmp_avx512, simd_u64_cmp_avx2, filter_u64_with): |t: u64| move |v| v < t,
        filter_u64_le(u64, u64_slice, OP_LE, simd_u64_cmp_avx512, simd_u64_cmp_avx2, filter_u64_with): |t: u64| move |v| v <= t,
        filter_u64_eq(u64, u64_slice, OP_EQ, simd_u64_cmp_avx512, simd_u64_cmp_avx2, filter_u64_with): |t: u64| move |v| v == t,
        filter_u64_ne(u64, u64_slice, OP_NE, simd_u64_cmp_avx512, simd_u64_cmp_avx2, filter_u64_with): |t: u64| move |v| v != t,
        filter_f64_gt(f64, f64_slice, OP_GT, simd_f64_cmp_avx512, simd_f64_cmp_avx2, filter_f64_with): |t: f64| move |v| v > t,
        filter_f64_ge(f64, f64_slice, OP_GE, simd_f64_cmp_avx512, simd_f64_cmp_avx2, filter_f64_with): |t: f64| move |v| v >= t,
        filter_f64_lt(f64, f64_slice, OP_LT, simd_f64_cmp_avx512, simd_f64_cmp_avx2, filter_f64_with): |t: f64| move |v| v < t,
        filter_f64_le(f64, f64_slice, OP_LE, simd_f64_cmp_avx512, simd_f64_cmp_avx2, filter_f64_with): |t: f64| move |v| v <= t,
        filter_f64_eq(f64, f64_slice, OP_EQ, simd_f64_cmp_avx512, simd_f64_cmp_avx2, filter_f64_with): |t: f64| move |v| v == t,
        filter_f64_ne(f64, f64_slice, OP_NE, simd_f64_cmp_avx512, simd_f64_cmp_avx2, filter_f64_with): |t: f64| move |v| v != t,
    }
    def_filter_between_ops! {
        filter_i64_between(i64, i64_slice, simd_i64_between_avx512, simd_i64_between_avx2, filter_i64_with),
        filter_u64_between(u64, u64_slice, simd_u64_between_avx512, simd_u64_between_avx2, filter_u64_with),
        filter_f64_between(f64, f64_slice, simd_f64_between_avx512, simd_f64_between_avx2, filter_f64_with),
    }

    pub fn filter_bool_eq(&self, col: usize, expected: bool, sel: &mut SelectionMask) {
        let ColumnData::Bool(words) = &self.cols[col] else {
            sel.reset_none(self.len);
            return;
        };
        let valid = &self.validity[col];
        let nw = sel.words.len().min(words.len()).min(valid.len());
        for wi in 0..nw {
            sel.words[wi] &= valid[wi] & if expected { words[wi] } else { !words[wi] };
        }
        sel.trim_tail();
    }

    pub fn filter_dict_eq(&self, col: usize, needle: &str, sel: &mut SelectionMask) {
        let Some(target) = self.dict_lookup(col, needle) else {
            sel.reset_none(self.len);
            return;
        };
        let ColumnData::DictStr { codes, .. } = &self.cols[col] else {
            sel.reset_none(self.len);
            return;
        };
        filter_dict_codes(codes, self.len, &self.validity[col], target, false, sel);
    }

    pub fn filter_dict_ne(&self, col: usize, needle: &str, sel: &mut SelectionMask) {
        let Some(target) = self.dict_lookup(col, needle) else {
            sel.and_words(&self.validity[col]);
            return;
        };
        let ColumnData::DictStr { codes, .. } = &self.cols[col] else {
            sel.reset_none(self.len);
            return;
        };
        filter_dict_codes(codes, self.len, &self.validity[col], target, true, sel);
    }

    pub fn filter_raw_mask(&self, col: usize, mask: &JsonMask, sel: &mut SelectionMask) {
        let valid = &self.validity[col];
        let nw = sel.words.len().min(valid.len()).min(self.len.div_ceil(64));
        match &self.cols[col] {
            ColumnData::RawStr { spans, bytes } => {
                for (wi, (sw, &vw)) in sel.words[..nw].iter_mut().zip(&valid[..nw]).enumerate() {
                    let (mut cur, mut kept) = (*sw & vw, 0u64);
                    while cur != 0 {
                        let bi = cur.trailing_zeros() as usize;
                        cur &= cur.wrapping_sub(1);
                        let (s, e) = spans[(wi << 6) + bi];
                        if mask.matches(&bytes[s as usize..e as usize]) {
                            kept |= 1u64 << bi;
                        }
                    }
                    *sw = kept;
                }
            }
            ColumnData::DictStr { codes, dict, .. } => {
                if dict.len() <= 256 {
                    let mut hit_bits = [0u64; 4];
                    for (ci, s) in dict.iter().enumerate() {
                        if mask.matches(s.as_bytes()) {
                            hit_bits[ci >> 6] |= 1u64 << (ci & 63);
                        }
                    }
                    for (wi, (sw, &vw)) in sel.words[..nw].iter_mut().zip(&valid[..nw]).enumerate()
                    {
                        let (mut cur, mut kept) = (*sw & vw, 0u64);
                        while cur != 0 {
                            let bi = cur.trailing_zeros() as usize;
                            cur &= cur.wrapping_sub(1);
                            let c = codes.get_usize((wi << 6) + bi);
                            if c < dict.len() && ((hit_bits[c >> 6] >> (c & 63)) & 1) != 0 {
                                kept |= 1u64 << bi;
                            }
                        }
                        *sw = kept;
                    }
                } else {
                    let hits: Vec<bool> = dict.iter().map(|s| mask.matches(s.as_bytes())).collect();
                    for (wi, (sw, &vw)) in sel.words[..nw].iter_mut().zip(&valid[..nw]).enumerate()
                    {
                        let (mut cur, mut kept) = (*sw & vw, 0u64);
                        while cur != 0 {
                            let bi = cur.trailing_zeros() as usize;
                            cur &= cur.wrapping_sub(1);
                            if hits
                                .get(codes.get_usize((wi << 6) + bi))
                                .copied()
                                .unwrap_or(false)
                            {
                                kept |= 1u64 << bi;
                            }
                        }
                        *sw = kept;
                    }
                }
            }
            _ => sel.reset_none(self.len),
        }
    }

    pub fn filter_str_eq(&self, col: usize, needle: &str, sel: &mut SelectionMask) {
        match &self.cols[col] {
            ColumnData::DictStr { .. } => self.filter_dict_eq(col, needle, sel),
            ColumnData::RawStr { spans, bytes } => {
                let valid = &self.validity[col];
                let nw = sel.words.len().min(valid.len()).min(self.len.div_ceil(64));
                let nb = needle.as_bytes();
                for (wi, (sw, &vw)) in sel.words[..nw].iter_mut().zip(&valid[..nw]).enumerate() {
                    let (mut cur, mut kept) = (*sw & vw, 0u64);
                    while cur != 0 {
                        let bi = cur.trailing_zeros() as usize;
                        cur &= cur.wrapping_sub(1);
                        let (s, e) = spans[(wi << 6) + bi];
                        if &bytes[s as usize..e as usize] == nb {
                            kept |= 1u64 << bi;
                        }
                    }
                    *sw = kept;
                }
            }
            _ => sel.reset_none(self.len),
        }
    }

    pub fn filter_str_contains(&self, col: usize, needle: &str, sel: &mut SelectionMask) {
        if needle.is_empty() {
            sel.and_words(&self.validity[col]);
            return;
        }
        let valid = &self.validity[col];
        let nw = sel.words.len().min(valid.len()).min(self.len.div_ceil(64));
        match &self.cols[col] {
            ColumnData::DictStr { codes, dict, .. } => {
                if dict.len() <= 256 {
                    let mut hit_bits = [0u64; 4];
                    for (ci, s) in dict.iter().enumerate() {
                        if s.contains(needle) {
                            hit_bits[ci >> 6] |= 1u64 << (ci & 63);
                        }
                    }
                    for (wi, (sw, &vw)) in sel.words[..nw].iter_mut().zip(&valid[..nw]).enumerate()
                    {
                        let (mut cur, mut kept) = (*sw & vw, 0u64);
                        while cur != 0 {
                            let bi = cur.trailing_zeros() as usize;
                            cur &= cur.wrapping_sub(1);
                            let c = codes.get_usize((wi << 6) + bi);
                            if c < dict.len() && ((hit_bits[c >> 6] >> (c & 63)) & 1) != 0 {
                                kept |= 1u64 << bi;
                            }
                        }
                        *sw = kept;
                    }
                } else {
                    let hits: Vec<bool> = dict.iter().map(|s| s.contains(needle)).collect();
                    for (wi, (sw, &vw)) in sel.words[..nw].iter_mut().zip(&valid[..nw]).enumerate()
                    {
                        let (mut cur, mut kept) = (*sw & vw, 0u64);
                        while cur != 0 {
                            let bi = cur.trailing_zeros() as usize;
                            cur &= cur.wrapping_sub(1);
                            if hits
                                .get(codes.get_usize((wi << 6) + bi))
                                .copied()
                                .unwrap_or(false)
                            {
                                kept |= 1u64 << bi;
                            }
                        }
                        *sw = kept;
                    }
                }
            }
            ColumnData::RawStr { spans, bytes } => {
                let nb = needle.as_bytes();
                let n0 = nb[0];
                let nlen = nb.len();
                for (wi, (sw, &vw)) in sel.words[..nw].iter_mut().zip(&valid[..nw]).enumerate() {
                    let (mut cur, mut kept) = (*sw & vw, 0u64);
                    while cur != 0 {
                        let bi = cur.trailing_zeros() as usize;
                        cur &= cur.wrapping_sub(1);
                        let (s, e) = spans[(wi << 6) + bi];
                        let hay = &bytes[s as usize..e as usize];
                        if hay.len() >= nlen && slice_contains_fast(hay, nb, n0) {
                            kept |= 1u64 << bi;
                        }
                    }
                    *sw = kept;
                }
            }
            _ => sel.reset_none(self.len),
        }
    }

    #[inline(always)]
    fn for_each_sel<T: Copy>(
        &self,
        col: usize,
        vals: &[T],
        sel: &SelectionMask,
        mut f: impl FnMut(T),
    ) {
        let valid = &self.validity[col];
        let nw = sel.words.len().min(valid.len()).min(self.len.div_ceil(64));
        for (wi, chunk) in vals[..self.len].chunks(64).enumerate().take(nw) {
            let mut m = sel.words[wi] & valid[wi];
            while m != 0 {
                let bi = m.trailing_zeros() as usize;
                m &= m.wrapping_sub(1);
                f(chunk[bi]);
            }
        }
    }

    def_batch_sum_int!(
        sum_u64,
        u64,
        U64,
        I64,
        simd_sum_u64_avx512,
        simd_sum_u64_avx2,
        0u64,
        u64::wrapping_add,
        |v: i64| u64::try_from(v).ok()
    );
    def_batch_sum_int!(
        sum_i64,
        i64,
        I64,
        U64,
        simd_sum_i64_avx512,
        simd_sum_i64_avx2,
        0i64,
        i64::wrapping_add,
        |v: u64| Some(v as i64)
    );

    pub fn sum_f64(&self, col: usize, sel: &SelectionMask) -> f64 {
        if let ColumnData::F64(vals) = &self.cols[col] {
            let (vals, valid) = (&vals[..self.len], &self.validity[col]);
            return crate::dispatch_arch! {
                avx512f(vals.len() >= 8 && crate::detect::bmi2_popcnt()) => unsafe { simd_sum_f64_avx512(vals, valid, sel) },
                avx2(vals.len() >= 4 && crate::detect::bmi2_popcnt()) => unsafe { simd_sum_f64_avx2(vals, valid, sel) },
                scalar => scalar_sum_f64(vals, valid, sel),
            };
        }
        let mut acc = 0.0f64;
        match &self.cols[col] {
            ColumnData::I64(vals) => self.for_each_sel(col, vals, sel, |v| acc += v as f64),
            ColumnData::U64(vals) => self.for_each_sel(col, vals, sel, |v| acc += v as f64),
            _ => {}
        }
        acc
    }

    def_batch_minmax_int!(
        min_max_u64,
        u64,
        U64,
        I64,
        u64::MAX,
        u64::MIN,
        simd_minmax_u64_avx512
    );
    def_batch_minmax_int!(
        min_max_i64,
        i64,
        I64,
        U64,
        i64::MAX,
        i64::MIN,
        simd_minmax_i64_avx512
    );

    pub fn min_max_f64(&self, col: usize, sel: &SelectionMask) -> Option<(f64, f64)> {
        if let ColumnData::F64(vals) = &self.cols[col] {
            let (vals, valid) = (&vals[..self.len], &self.validity[col]);
            return crate::dispatch_arch! {
                avx512f(vals.len() >= 8 && crate::detect::bmi2_popcnt()) => unsafe { simd_minmax_f64_avx512(vals, valid, sel) },
                scalar => scalar_minmax_f64(vals, valid, sel),
            };
        }
        let (mut lo, mut hi, mut any) = (f64::INFINITY, f64::NEG_INFINITY, false);
        let mut fold = |v: f64| {
            if !v.is_nan() {
                lo = lo.min(v);
                hi = hi.max(v);
                any = true;
            }
        };
        match &self.cols[col] {
            ColumnData::I64(vals) => self.for_each_sel(col, vals, sel, |v| fold(v as f64)),
            ColumnData::U64(vals) => self.for_each_sel(col, vals, sel, |v| fold(v as f64)),
            _ => return None,
        }
        any.then_some((lo, hi))
    }

    pub fn collect_u64(&self, col: usize, sel: &SelectionMask, out: &mut Vec<u64>) {
        match &self.cols[col] {
            ColumnData::U64(vals) => {
                collect_64_simd(&vals[..self.len], &self.validity[col], sel, out)
            }
            ColumnData::I64(vals) => self.for_each_sel(col, vals, sel, |v| {
                if v >= 0 {
                    out.push(v as u64);
                }
            }),
            _ => {}
        }
    }

    pub fn collect_i64(&self, col: usize, sel: &SelectionMask, out: &mut Vec<i64>) {
        match &self.cols[col] {
            ColumnData::I64(vals) => {
                collect_64_simd(&vals[..self.len], &self.validity[col], sel, out)
            }
            ColumnData::U64(vals) => self.for_each_sel(col, vals, sel, |v| {
                if let Ok(x) = i64::try_from(v) {
                    out.push(x);
                }
            }),
            _ => {}
        }
    }

    pub fn collect_f64(&self, col: usize, sel: &SelectionMask, out: &mut Vec<f64>) {
        match &self.cols[col] {
            ColumnData::F64(vals) => {
                collect_64_simd(&vals[..self.len], &self.validity[col], sel, out)
            }
            ColumnData::I64(vals) => self.for_each_sel(col, vals, sel, |v| out.push(v as f64)),
            ColumnData::U64(vals) => self.for_each_sel(col, vals, sel, |v| out.push(v as f64)),
            _ => {}
        }
    }

    pub fn collect_str(&self, col: usize, sel: &SelectionMask, out: &mut Vec<String>) {
        let valid = &self.validity[col];
        let nw = sel.words.len().min(valid.len()).min(self.len.div_ceil(64));
        match &self.cols[col] {
            ColumnData::DictStr { codes, dict, .. } => {
                for (wi, (&sw, &vw)) in sel.words.iter().zip(valid).enumerate().take(nw) {
                    let mut m = sw & vw;
                    while m != 0 {
                        let bi = m.trailing_zeros() as usize;
                        m &= m.wrapping_sub(1);
                        if let Some(s) = dict.get(codes.get_usize((wi << 6) + bi)) {
                            out.push(s.clone());
                        }
                    }
                }
            }
            ColumnData::RawStr { spans, bytes } => {
                for (wi, (&sw, &vw)) in sel.words.iter().zip(valid).enumerate().take(nw) {
                    let mut m = sw & vw;
                    while m != 0 {
                        let bi = m.trailing_zeros() as usize;
                        m &= m.wrapping_sub(1);
                        let (s, e) = spans[(wi << 6) + bi];
                        if let Ok(text) = core::str::from_utf8(&bytes[s as usize..e as usize]) {
                            out.push(String::from(text));
                        }
                    }
                }
            }
            _ => {}
        }
    }

    pub fn group_count_dict(&self, col: usize, sel: &SelectionMask) -> Vec<(String, usize)> {
        let ColumnData::DictStr { codes, dict, .. } = &self.cols[col] else {
            return Vec::new();
        };
        if self.len == 0 || dict.is_empty() {
            return Vec::new();
        }
        let mut local = vec![(0i64, 0usize); dict.len()];
        accumulate_dict_codes(
            codes,
            &sel.words,
            &self.validity[col],
            None,
            None,
            self.len,
            &mut local,
        );
        let mut out: Vec<(String, usize)> = dict
            .iter()
            .zip(local)
            .filter(|(_, (_, c))| *c > 0)
            .map(|(k, (_, c))| (k.clone(), c))
            .collect();
        out.sort_by(|a, b| a.0.cmp(&b.0));
        out
    }

    pub fn group_sum_i64_dict(
        &self,
        group_col: usize,
        val_col: usize,
        sel: &SelectionMask,
    ) -> Vec<(String, i64, usize)> {
        let ColumnData::DictStr { codes, dict, .. } = &self.cols[group_col] else {
            return Vec::new();
        };
        let raw_slice: &[i64] = match &self.cols[val_col] {
            ColumnData::I64(v) => v,
            // SAFETY: bit-level wrapping add over 64-bit integers.
            ColumnData::U64(v) => unsafe {
                core::slice::from_raw_parts(v.as_ptr() as *const i64, v.len())
            },
            _ => return Vec::new(),
        };
        if self.len == 0 || dict.is_empty() {
            return Vec::new();
        }
        let mut local = vec![(0i64, 0usize); dict.len()];
        accumulate_dict_codes(
            codes,
            &sel.words,
            &self.validity[group_col],
            Some(&self.validity[val_col]),
            Some(raw_slice),
            self.len,
            &mut local,
        );
        let mut out: Vec<(String, i64, usize)> = dict
            .iter()
            .zip(local)
            .filter(|(_, (_, c))| *c > 0)
            .map(|(k, (s, c))| (k.clone(), s, c))
            .collect();
        out.sort_by(|a, b| a.0.cmp(&b.0));
        out
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fold_top_k_ord(
        &self,
        col: usize,
        sel: &SelectionMask,
        kind: ColKind,
        k: usize,
        descending: bool,
        has_floor: &mut bool,
        floor: &mut u64,
        heap: &mut crate::bpath_prim::Heap4<()>,
    ) {
        if k == 0 || self.len == 0 {
            return;
        }
        let valid = &self.validity[col];
        let nw = sel.words.len().min(valid.len()).min(self.len.div_ceil(64));
        let (mut hf, mut fl) = (*has_floor, *floor);
        match (kind, &self.cols[col]) {
            (ColKind::U64, ColumnData::U64(vals)) => {
                for (wi, &vw) in valid.iter().enumerate().take(nw) {
                    let mut m = sel.words[wi] & vw;
                    let base = wi << 6;
                    while m != 0 {
                        let bi = m.trailing_zeros() as usize;
                        m &= m.wrapping_sub(1);
                        let v = vals[base + bi];
                        let key = if descending { v } else { !v };
                        heap.push_top_k_with_floor(k, &mut hf, &mut fl, key, ());
                    }
                }
            }
            (ColKind::U64, ColumnData::I64(vals)) => {
                for (wi, &vw) in valid.iter().enumerate().take(nw) {
                    let mut m = sel.words[wi] & vw;
                    let base = wi << 6;
                    while m != 0 {
                        let bi = m.trailing_zeros() as usize;
                        m &= m.wrapping_sub(1);
                        if let Ok(v) = u64::try_from(vals[base + bi]) {
                            let key = if descending { v } else { !v };
                            heap.push_top_k_with_floor(k, &mut hf, &mut fl, key, ());
                        }
                    }
                }
            }
            (ColKind::I64, ColumnData::I64(vals)) => {
                for (wi, &vw) in valid.iter().enumerate().take(nw) {
                    let mut m = sel.words[wi] & vw;
                    let base = wi << 6;
                    while m != 0 {
                        let bi = m.trailing_zeros() as usize;
                        m &= m.wrapping_sub(1);
                        let ord = crate::bpath_prim::i64_to_ord64(vals[base + bi]);
                        let key = if descending { ord } else { !ord };
                        heap.push_top_k_with_floor(k, &mut hf, &mut fl, key, ());
                    }
                }
            }
            (ColKind::I64, ColumnData::U64(vals)) => {
                for (wi, &vw) in valid.iter().enumerate().take(nw) {
                    let mut m = sel.words[wi] & vw;
                    let base = wi << 6;
                    while m != 0 {
                        let bi = m.trailing_zeros() as usize;
                        m &= m.wrapping_sub(1);
                        if let Ok(v) = i64::try_from(vals[base + bi]) {
                            let ord = crate::bpath_prim::i64_to_ord64(v);
                            let key = if descending { ord } else { !ord };
                            heap.push_top_k_with_floor(k, &mut hf, &mut fl, key, ());
                        }
                    }
                }
            }
            (ColKind::F64, ColumnData::F64(vals)) => {
                for (wi, &vw) in valid.iter().enumerate().take(nw) {
                    let mut m = sel.words[wi] & vw;
                    let base = wi << 6;
                    while m != 0 {
                        let bi = m.trailing_zeros() as usize;
                        m &= m.wrapping_sub(1);
                        let v = vals[base + bi];
                        if !v.is_nan() {
                            let ord = crate::bpath_prim::f64_to_ord64(v);
                            let key = if descending { ord } else { !ord };
                            heap.push_top_k_with_floor(k, &mut hf, &mut fl, key, ());
                        }
                    }
                }
            }
            (ColKind::F64, ColumnData::I64(vals)) => {
                for (wi, &vw) in valid.iter().enumerate().take(nw) {
                    let mut m = sel.words[wi] & vw;
                    let base = wi << 6;
                    while m != 0 {
                        let bi = m.trailing_zeros() as usize;
                        m &= m.wrapping_sub(1);
                        let ord = crate::bpath_prim::f64_to_ord64(vals[base + bi] as f64);
                        let key = if descending { ord } else { !ord };
                        heap.push_top_k_with_floor(k, &mut hf, &mut fl, key, ());
                    }
                }
            }
            (ColKind::F64, ColumnData::U64(vals)) => {
                for (wi, &vw) in valid.iter().enumerate().take(nw) {
                    let mut m = sel.words[wi] & vw;
                    let base = wi << 6;
                    while m != 0 {
                        let bi = m.trailing_zeros() as usize;
                        m &= m.wrapping_sub(1);
                        let ord = crate::bpath_prim::f64_to_ord64(vals[base + bi] as f64);
                        let key = if descending { ord } else { !ord };
                        heap.push_top_k_with_floor(k, &mut hf, &mut fl, key, ());
                    }
                }
            }
            _ => {}
        }
        *has_floor = hf;
        *floor = fl;
    }

    /// Return the top-`k` `u64` values (sorted descending when `descending == true`, ascending
    /// otherwise) over rows selected by `sel`, powered by `bpath`'s SoA 4-ary `Heap4`.
    pub fn top_k_u64(
        &self,
        col: usize,
        sel: &SelectionMask,
        k: usize,
        descending: bool,
    ) -> Vec<u64> {
        if k == 0 || self.len == 0 {
            return Vec::new();
        }
        let mut heap = crate::bpath_prim::Heap4::<()>::with_capacity(k);
        let (mut hf, mut fl) = (false, 0u64);
        self.fold_top_k_ord(
            col,
            sel,
            ColKind::U64,
            k,
            descending,
            &mut hf,
            &mut fl,
            &mut heap,
        );
        let mut out = Vec::with_capacity(heap.len());
        while let Some((key, ())) = heap.pop() {
            out.push(if descending { key } else { !key });
        }
        out.reverse();
        out
    }

    /// Return the top-`k` `i64` values over rows selected by `sel`, powered by `bpath`'s SoA `Heap4`.
    pub fn top_k_i64(
        &self,
        col: usize,
        sel: &SelectionMask,
        k: usize,
        descending: bool,
    ) -> Vec<i64> {
        if k == 0 || self.len == 0 {
            return Vec::new();
        }
        let mut heap = crate::bpath_prim::Heap4::<()>::with_capacity(k);
        let (mut hf, mut fl) = (false, 0u64);
        self.fold_top_k_ord(
            col,
            sel,
            ColKind::I64,
            k,
            descending,
            &mut hf,
            &mut fl,
            &mut heap,
        );
        let mut out = Vec::with_capacity(heap.len());
        while let Some((key, ())) = heap.pop() {
            let ord = if descending { key } else { !key };
            out.push(crate::bpath_prim::ord64_to_i64(ord));
        }
        out.reverse();
        out
    }

    /// Return the top-`k` non-`NaN` `f64` values over rows selected by `sel`, powered by
    /// `bpath`'s IEEE-754 bijection `f64_to_ord64` + SoA `Heap4`.
    pub fn top_k_f64(
        &self,
        col: usize,
        sel: &SelectionMask,
        k: usize,
        descending: bool,
    ) -> Vec<f64> {
        if k == 0 || self.len == 0 {
            return Vec::new();
        }
        let mut heap = crate::bpath_prim::Heap4::<()>::with_capacity(k);
        let (mut hf, mut fl) = (false, 0u64);
        self.fold_top_k_ord(
            col,
            sel,
            ColKind::F64,
            k,
            descending,
            &mut hf,
            &mut fl,
            &mut heap,
        );
        let mut out = Vec::with_capacity(heap.len());
        while let Some((key, ())) = heap.pop() {
            let ord = if descending { key } else { !key };
            out.push(crate::bpath_prim::ord64_to_f64(ord));
        }
        out.reverse();
        out
    }
}

fn accumulate_dict_codes(
    codes: &DictCodes,
    sel_words: &[u64],
    g_valid: &[u64],
    v_valid: Option<&[u64]>,
    raw_vals: Option<&[i64]>,
    n_rows: usize,
    local: &mut [(i64, usize)],
) {
    #[cfg(all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ))]
    if crate::detect::bmi2_popcnt() {
        #[target_feature(enable = "bmi1,bmi2,lzcnt,popcnt")]
        unsafe fn fast(
            codes: &DictCodes,
            sel_words: &[u64],
            g_valid: &[u64],
            v_valid: Option<&[u64]>,
            raw_vals: Option<&[i64]>,
            n_rows: usize,
            local: &mut [(i64, usize)],
        ) {
            accumulate_dict_codes_core(codes, sel_words, g_valid, v_valid, raw_vals, n_rows, local);
        }
        unsafe { fast(codes, sel_words, g_valid, v_valid, raw_vals, n_rows, local) };
        return;
    }
    accumulate_dict_codes_core(codes, sel_words, g_valid, v_valid, raw_vals, n_rows, local);
}

#[inline(always)]
fn accumulate_dict_codes_core(
    codes: &DictCodes,
    sel_words: &[u64],
    g_valid: &[u64],
    v_valid: Option<&[u64]>,
    raw_vals: Option<&[i64]>,
    n_rows: usize,
    local: &mut [(i64, usize)],
) {
    let nw = n_rows
        .div_ceil(64)
        .min(sel_words.len())
        .min(g_valid.len())
        .min(v_valid.map_or(usize::MAX, |v| v.len()));
    let last_mask = tail_mask(n_rows);
    // Fast 4-way replicated stack histograms for skewed low-cardinality dictionaries (<= 64 keys),
    // eliminating 5-6 cycle store-to-load forwarding stalls on hot keys (e.g. 99.7% single region).
    if local.len() <= 64 {
        let dlen = local.len();
        let mut bank0 = [(0i64, 0usize); 64];
        let mut bank1 = [(0i64, 0usize); 64];
        let mut bank2 = [(0i64, 0usize); 64];
        let mut bank3 = [(0i64, 0usize); 64];
        macro_rules! acc_full_4way {
            ($cs:expr, $base:expr) => {{
                let slice = &$cs[$base..$base + 64];
                if let Some(rv) = raw_vals {
                    let rvs = &rv[$base..$base + 64];
                    let mut i = 0usize;
                    while i < 64 {
                        let (c0, c1, c2, c3) = (
                            slice[i] as usize,
                            slice[i + 1] as usize,
                            slice[i + 2] as usize,
                            slice[i + 3] as usize,
                        );
                        if c0 < dlen {
                            bank0[c0].0 = bank0[c0].0.wrapping_add(rvs[i]);
                            bank0[c0].1 += 1;
                        }
                        if c1 < dlen {
                            bank1[c1].0 = bank1[c1].0.wrapping_add(rvs[i + 1]);
                            bank1[c1].1 += 1;
                        }
                        if c2 < dlen {
                            bank2[c2].0 = bank2[c2].0.wrapping_add(rvs[i + 2]);
                            bank2[c2].1 += 1;
                        }
                        if c3 < dlen {
                            bank3[c3].0 = bank3[c3].0.wrapping_add(rvs[i + 3]);
                            bank3[c3].1 += 1;
                        }
                        i += 4;
                    }
                } else {
                    let mut i = 0usize;
                    while i < 64 {
                        let (c0, c1, c2, c3) = (
                            slice[i] as usize,
                            slice[i + 1] as usize,
                            slice[i + 2] as usize,
                            slice[i + 3] as usize,
                        );
                        if c0 < dlen {
                            bank0[c0].1 += 1;
                        }
                        if c1 < dlen {
                            bank1[c1].1 += 1;
                        }
                        if c2 < dlen {
                            bank2[c2].1 += 1;
                        }
                        if c3 < dlen {
                            bank3[c3].1 += 1;
                        }
                        i += 4;
                    }
                }
            }};
        }
        for wi in 0..nw {
            let mut m = sel_words[wi] & g_valid[wi] & v_valid.map_or(u64::MAX, |v| v[wi]);
            if wi + 1 == nw {
                m &= last_mask;
            }
            let base = wi << 6;
            if m == u64::MAX && base + 64 <= n_rows {
                match codes {
                    DictCodes::U8(c8) => acc_full_4way!(c8, base),
                    DictCodes::U16(c16) => acc_full_4way!(c16, base),
                }
            } else {
                while m != 0 {
                    let bi = m.trailing_zeros() as usize;
                    m &= m.wrapping_sub(1);
                    let row = base + bi;
                    let c = codes.get_usize(row);
                    if c < dlen {
                        if let Some(rv) = raw_vals {
                            bank0[c].0 = bank0[c].0.wrapping_add(rv[row]);
                        }
                        bank0[c].1 += 1;
                    }
                }
            }
        }
        for c in 0..dlen {
            local[c].0 = local[c]
                .0
                .wrapping_add(bank0[c].0)
                .wrapping_add(bank1[c].0)
                .wrapping_add(bank2[c].0)
                .wrapping_add(bank3[c].0);
            local[c].1 += bank0[c].1 + bank1[c].1 + bank2[c].1 + bank3[c].1;
        }
        return;
    }
    macro_rules! acc_full_word {
        ($cs:expr, $base:expr) => {{
            let slice = &$cs[$base..$base + 64];
            if let Some(rv) = raw_vals {
                for (&c, &v) in slice.iter().zip(&rv[$base..$base + 64]) {
                    if let Some(e) = local.get_mut(c as usize) {
                        e.0 = e.0.wrapping_add(v);
                        e.1 += 1;
                    }
                }
            } else {
                for &c in slice {
                    if let Some(e) = local.get_mut(c as usize) {
                        e.1 += 1;
                    }
                }
            }
        }};
    }
    for wi in 0..nw {
        let mut m = sel_words[wi] & g_valid[wi] & v_valid.map_or(u64::MAX, |v| v[wi]);
        if wi + 1 == nw {
            m &= last_mask;
        }
        let base = wi << 6;
        if m == u64::MAX && base + 64 <= n_rows {
            match codes {
                DictCodes::U8(c8) => acc_full_word!(c8, base),
                DictCodes::U16(c16) => acc_full_word!(c16, base),
            }
        } else {
            while m != 0 {
                let bi = m.trailing_zeros() as usize;
                m &= m.wrapping_sub(1);
                let row = base + bi;
                if let Some(e) = local.get_mut(codes.get_usize(row)) {
                    if let Some(rv) = raw_vals {
                        e.0 = e.0.wrapping_add(rv[row]);
                    }
                    e.1 += 1;
                }
            }
        }
    }
}

/// Multi-batch incremental `GROUP BY` accumulator over dictionary-encoded string keys.
#[derive(Clone, Debug, Default)]
pub struct DictGroupAcc {
    key_to_id: HashMap<String, usize>,
    keys: Vec<String>,
    counts: Vec<usize>,
    sums: Vec<i64>,
    scratch_map: Vec<usize>,
    scratch_local: Vec<(i64, usize)>,
}

impl DictGroupAcc {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    fn map_batch_dict(&mut self, dict: &[String]) {
        self.scratch_map.clear();
        self.scratch_map.reserve(dict.len());
        for d in dict {
            if let Some(&gid) = self.key_to_id.get(d.as_str()) {
                self.scratch_map.push(gid);
            } else {
                let gid = self.keys.len();
                self.keys.push(d.clone());
                self.counts.push(0);
                self.sums.push(0);
                self.key_to_id.insert(d.clone(), gid);
                self.scratch_map.push(gid);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn acc_batch_core(
        &mut self,
        dict: &[String],
        codes: &DictCodes,
        sel_words: &[u64],
        g_valid: &[u64],
        v_valid: Option<&[u64]>,
        raw_vals: Option<&[i64]>,
        n_rows: usize,
    ) {
        if n_rows == 0 || dict.is_empty() {
            return;
        }
        self.map_batch_dict(dict);
        self.scratch_local.clear();
        self.scratch_local.resize(dict.len(), (0i64, 0usize));
        accumulate_dict_codes(
            codes,
            sel_words,
            g_valid,
            v_valid,
            raw_vals,
            n_rows,
            &mut self.scratch_local,
        );
        for (&gid, &(s, c)) in self.scratch_map.iter().zip(&self.scratch_local) {
            self.sums[gid] = self.sums[gid].wrapping_add(s);
            self.counts[gid] += c;
        }
    }

    pub fn accumulate_count_batch(
        &mut self,
        dict: &[String],
        codes: &DictCodes,
        sel_words: &[u64],
        valid_words: &[u64],
        n_rows: usize,
    ) {
        self.acc_batch_core(dict, codes, sel_words, valid_words, None, None, n_rows);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn accumulate_sum_i64_batch(
        &mut self,
        dict: &[String],
        codes: &DictCodes,
        vals: &ColumnData,
        sel_words: &[u64],
        g_valid: &[u64],
        v_valid: &[u64],
        n_rows: usize,
    ) {
        let raw_slice: &[i64] = match vals {
            ColumnData::I64(v) => v,
            // SAFETY: bit-level wrapping add over 64-bit integers.
            ColumnData::U64(v) => unsafe {
                core::slice::from_raw_parts(v.as_ptr() as *const i64, v.len())
            },
            _ => return,
        };
        self.acc_batch_core(
            dict,
            codes,
            sel_words,
            g_valid,
            Some(v_valid),
            Some(raw_slice),
            n_rows,
        );
    }

    pub fn merge(&mut self, other: Self) {
        for (i, k) in other.keys.into_iter().enumerate() {
            let (cnt, sum) = (other.counts[i], other.sums[i]);
            if cnt == 0 {
                continue;
            }
            if let Some(&gid) = self.key_to_id.get(k.as_str()) {
                self.counts[gid] += cnt;
                self.sums[gid] = self.sums[gid].wrapping_add(sum);
            } else {
                let gid = self.keys.len();
                self.keys.push(k.clone());
                self.counts.push(cnt);
                self.sums.push(sum);
                self.key_to_id.insert(k, gid);
            }
        }
    }

    pub fn finish_counts(self) -> Vec<(String, usize)> {
        let mut out: Vec<_> = self
            .keys
            .into_iter()
            .zip(self.counts)
            .filter(|(_, c)| *c > 0)
            .collect();
        out.sort_by(|a, b| a.0.cmp(&b.0));
        out
    }

    pub fn finish_sums(self) -> Vec<(String, i64, usize)> {
        let mut out: Vec<_> = self
            .keys
            .into_iter()
            .zip(self.sums.into_iter().zip(self.counts))
            .filter(|(_, (_, c))| *c > 0)
            .map(|(k, (s, c))| (k, s, c))
            .collect();
        out.sort_by(|a, b| a.0.cmp(&b.0));
        out
    }
}

const OP_GT: u8 = 0;
const OP_GE: u8 = 1;
const OP_LT: u8 = 2;
const OP_LE: u8 = 3;
const OP_EQ: u8 = 4;
const OP_NE: u8 = 5;

#[inline(always)]
fn eval_ord<T: PartialOrd + PartialEq, const OP: u8>(v: T, t: T) -> bool {
    match OP {
        OP_GT => v > t,
        OP_GE => v >= t,
        OP_LT => v < t,
        OP_LE => v <= t,
        OP_EQ => v == t,
        _ => v != t,
    }
}

#[inline]
fn scalar_num_cmp<T: Copy>(
    vals: &[T],
    valid: &[u64],
    sel: &mut SelectionMask,
    pred: impl Fn(T) -> bool,
) {
    let nw = sel.words.len().min(valid.len());
    for (wi, chunk) in vals.chunks(64).enumerate().take(nw) {
        let cur = sel.words[wi] & valid[wi];
        if cur == 0 {
            sel.words[wi] = 0;
            continue;
        }
        let mut m = 0u64;
        if cur.count_ones() <= 4 {
            let mut c = cur;
            while c != 0 {
                let bi = c.trailing_zeros() as usize;
                c &= c.wrapping_sub(1);
                if pred(chunk[bi]) {
                    m |= 1u64 << bi;
                }
            }
        } else {
            for (bi, &v) in chunk.iter().enumerate() {
                m |= u64::from(pred(v)) << bi;
            }
        }
        sel.words[wi] = cur & m;
    }
}

#[inline]
fn filter_dict_codes(
    codes: &DictCodes,
    n_rows: usize,
    valid: &[u64],
    target: u16,
    negate: bool,
    sel: &mut SelectionMask,
) {
    match codes {
        DictCodes::U8(v) => {
            if let Ok(t8) = u8::try_from(target) {
                filter_u8_codes(&v[..n_rows], t8, negate, Some(valid), sel);
            } else if negate {
                sel.and_words(valid);
            } else {
                sel.reset_none(n_rows);
            }
        }
        DictCodes::U16(v) => {
            let c = &v[..n_rows];
            crate::dispatch_arch! {
                avx512(c.len() >= 32) => unsafe { simd_dict_eq_avx512(c, valid, target, negate, sel) },
                avx2(c.len() >= 32) => unsafe { simd_dict_eq_avx2(c, valid, target, negate, sel) },
                scalar => scalar_num_cmp(c, valid, sel, |x| (x == target) ^ negate),
            }
        }
    }
}

crate::x86_sse2! {
    macro_rules! def_x86_cmp_word_loop {
        ($vals:expr, $valid:expr, $sel:expr, $w:expr, $step:expr, $scalar_fb:expr) => {{
            let nw = $sel.words.len().min($valid.len());
            for (wi, chunk) in $vals.chunks(64).enumerate().take(nw) {
                let cur = $sel.words[wi] & $valid[wi];
                if cur == 0 { $sel.words[wi] = 0; continue; }
                let mut m = 0u64;
                if cur.count_ones() <= 4 {
                    let mut c = cur;
                    while c != 0 {
                        let bi = c.trailing_zeros() as usize;
                        c &= c.wrapping_sub(1);
                        if $scalar_fb(chunk[bi]) { m |= 1u64 << bi; }
                    }
                } else {
                    let mut i = 0usize;
                    while i + $w <= chunk.len() { m |= $step(chunk.as_ptr().add(i)) << i; i += $w; }
                    while i < chunk.len() { if $scalar_fb(chunk[i]) { m |= 1u64 << i; } i += 1; }
                }
                $sel.words[wi] = cur & m;
            }
        }};
    }

    macro_rules! def_avx2_cmp_fns {
        ($fn_cmp:ident, $fn_btw:ident, $ty:ty, $setup1:expr, $step1:expr, $setup2:expr, $step2:expr) => {
            #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
            unsafe fn $fn_cmp<const OP: u8>(vals: &[$ty], valid: &[u64], thr: $ty, sel: &mut SelectionMask) {
                use crate::x86_arch::*;
                unsafe {
                    let st = $setup1(thr);
                    def_x86_cmp_word_loop!(vals, valid, sel, 4, |p| $step1(p, st), |v| eval_ord::<$ty, OP>(v, thr));
                }
            }
            #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
            unsafe fn $fn_btw(vals: &[$ty], valid: &[u64], lo: $ty, hi: $ty, sel: &mut SelectionMask) {
                use crate::x86_arch::*;
                unsafe {
                    let st = $setup2(lo, hi);
                    def_x86_cmp_word_loop!(vals, valid, sel, 4, |p| $step2(p, st), |v| v >= lo && v <= hi);
                }
            }
        };
    }

    def_avx2_cmp_fns!(
        simd_i64_cmp_avx2, simd_i64_between_avx2, i64,
        |thr: i64| _mm256_set1_epi64x(thr),
        |p: *const i64, vt| {
            let v = _mm256_loadu_si256(p as _);
            match OP {
                OP_GT => _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpgt_epi64(v, vt))) as u64,
                OP_GE => (!(_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpgt_epi64(vt, v))) as u64)) & 0xF,
                OP_LT => _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpgt_epi64(vt, v))) as u64,
                OP_LE => (!(_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpgt_epi64(v, vt))) as u64)) & 0xF,
                OP_EQ => _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(v, vt))) as u64,
                _ => (!(_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(v, vt))) as u64)) & 0xF,
            }
        },
        |lo: i64, hi: i64| (_mm256_set1_epi64x(lo), _mm256_set1_epi64x(hi)),
        |p: *const i64, (v_lo, v_hi)| {
            let v = _mm256_loadu_si256(p as _);
            (!(_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_or_si256(_mm256_cmpgt_epi64(v_lo, v), _mm256_cmpgt_epi64(v, v_hi)))) as u64)) & 0xF
        }
    );

    def_avx2_cmp_fns!(
        simd_u64_cmp_avx2, simd_u64_between_avx2, u64,
        |thr: u64| (_mm256_set1_epi64x(i64::MIN), _mm256_set1_epi64x((thr as i64) ^ i64::MIN)),
        |p: *const u64, (bias, vt)| {
            let v = _mm256_xor_si256(_mm256_loadu_si256(p as _), bias);
            match OP {
                OP_GT => _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpgt_epi64(v, vt))) as u64,
                OP_GE => (!(_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpgt_epi64(vt, v))) as u64)) & 0xF,
                OP_LT => _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpgt_epi64(vt, v))) as u64,
                OP_LE => (!(_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpgt_epi64(v, vt))) as u64)) & 0xF,
                OP_EQ => _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(v, vt))) as u64,
                _ => (!(_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(v, vt))) as u64)) & 0xF,
            }
        },
        |lo: u64, hi: u64| (_mm256_set1_epi64x(i64::MIN), _mm256_set1_epi64x((lo as i64) ^ i64::MIN), _mm256_set1_epi64x((hi as i64) ^ i64::MIN)),
        |p: *const u64, (bias, v_lo, v_hi)| {
            let v = _mm256_xor_si256(_mm256_loadu_si256(p as _), bias);
            (!(_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_or_si256(_mm256_cmpgt_epi64(v_lo, v), _mm256_cmpgt_epi64(v, v_hi)))) as u64)) & 0xF
        }
    );

    def_avx2_cmp_fns!(
        simd_f64_cmp_avx2, simd_f64_between_avx2, f64,
        |thr: f64| _mm256_set1_pd(thr),
        |p: *const f64, vt| {
            let v = _mm256_loadu_pd(p);
            let c = match OP {
                OP_GT => _mm256_cmp_pd::<_CMP_GT_OQ>(v, vt),
                OP_GE => _mm256_cmp_pd::<_CMP_GE_OQ>(v, vt),
                OP_LT => _mm256_cmp_pd::<_CMP_LT_OQ>(v, vt),
                OP_LE => _mm256_cmp_pd::<_CMP_LE_OQ>(v, vt),
                OP_EQ => _mm256_cmp_pd::<_CMP_EQ_OQ>(v, vt),
                _ => _mm256_cmp_pd::<_CMP_NEQ_UQ>(v, vt),
            };
            _mm256_movemask_pd(c) as u64
        },
        |lo: f64, hi: f64| (_mm256_set1_pd(lo), _mm256_set1_pd(hi)),
        |p: *const f64, (v_lo, v_hi)| {
            let v = _mm256_loadu_pd(p);
            _mm256_movemask_pd(_mm256_and_pd(_mm256_cmp_pd::<_CMP_GE_OQ>(v, v_lo), _mm256_cmp_pd::<_CMP_LE_OQ>(v, v_hi))) as u64
        }
    );

    #[target_feature(enable = "avx2")]
    unsafe fn simd_dict_eq_avx2(codes: &[u16], valid: &[u64], target: u16, negate: bool, sel: &mut SelectionMask) {
        use crate::x86_arch::*;
        unsafe {
            let tgt = _mm256_set1_epi16(target as i16);
            let nw = sel.words.len().min(valid.len());
            for (wi, chunk) in codes.chunks(64).enumerate().take(nw) {
                let cur = sel.words[wi] & valid[wi];
                if cur == 0 { sel.words[wi] = 0; continue; }
                let (mut m, mut i) = (0u64, 0usize);
                while i + 32 <= chunk.len() {
                    let eq0 = _mm256_cmpeq_epi16(_mm256_loadu_si256(chunk.as_ptr().add(i) as _), tgt);
                    let eq1 = _mm256_cmpeq_epi16(_mm256_loadu_si256(chunk.as_ptr().add(i + 16) as _), tgt);
                    let packed = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi16(eq0, eq1));
                    m |= u64::from(_mm256_movemask_epi8(packed) as u32) << i;
                    i += 32;
                }
                while i < chunk.len() { m |= u64::from(chunk[i] == target) << i; i += 1; }
                sel.words[wi] = cur & if negate { !m } else { m };
            }
            sel.trim_tail();
        }
    }

    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
    unsafe fn simd_sum_u64_avx2(vals: &[u64], valid: &[u64], sel: &SelectionMask) -> u64 {
        use crate::x86_arch::*;
        unsafe {
            let (mut a0, mut a1, mut a2, mut a3) = (
                _mm256_setzero_si256(),
                _mm256_setzero_si256(),
                _mm256_setzero_si256(),
                _mm256_setzero_si256(),
            );
            let mut scalar_acc = 0u64;
            let bit_shifts = _mm256_setr_epi64x(63, 62, 61, 60);
            let nw = sel.words.len().min(valid.len()).min(vals.len().div_ceil(64));
            for (wi, chunk) in vals.chunks(64).enumerate().take(nw) {
                let mut m = sel.words[wi] & valid[wi];
                if m == 0 {
                    continue;
                }
                if m == u64::MAX && chunk.len() == 64 {
                    let p = chunk.as_ptr() as *const __m256i;
                    for g in 0..4 {
                        let base = g * 4;
                        a0 = _mm256_add_epi64(a0, _mm256_loadu_si256(p.add(base)));
                        a1 = _mm256_add_epi64(a1, _mm256_loadu_si256(p.add(base + 1)));
                        a2 = _mm256_add_epi64(a2, _mm256_loadu_si256(p.add(base + 2)));
                        a3 = _mm256_add_epi64(a3, _mm256_loadu_si256(p.add(base + 3)));
                    }
                } else if chunk.len() == 64 && m.count_ones() >= 12 {
                    // Vectorized masked sum on AVX2 with dual accumulators (a0/a1) breaking loop-carried deps.
                    let p = chunk.as_ptr() as *const __m256i;
                    let zero = _mm256_setzero_si256();
                    let mut rem = m;
                    let mut k = 0usize;
                    while rem != 0 {
                        let nib0 = rem & 0xF;
                        if nib0 != 0 {
                            let v = _mm256_loadu_si256(p.add(k));
                            let mv = _mm256_sllv_epi64(_mm256_set1_epi64x(nib0 as i64), bit_shifts);
                            let mask = _mm256_cmpgt_epi64(zero, mv);
                            a0 = _mm256_add_epi64(a0, _mm256_and_si256(v, mask));
                        }
                        let nib1 = (rem >> 4) & 0xF;
                        if nib1 != 0 {
                            let v = _mm256_loadu_si256(p.add(k + 1));
                            let mv = _mm256_sllv_epi64(_mm256_set1_epi64x(nib1 as i64), bit_shifts);
                            let mask = _mm256_cmpgt_epi64(zero, mv);
                            a1 = _mm256_add_epi64(a1, _mm256_and_si256(v, mask));
                        }
                        rem >>= 8;
                        k += 2;
                    }
                } else {
                    while m != 0 {
                        let bi = m.trailing_zeros() as usize;
                        m &= m.wrapping_sub(1);
                        scalar_acc = scalar_acc.wrapping_add(chunk[bi]);
                    }
                }
            }
            let sum_v = _mm256_add_epi64(_mm256_add_epi64(a0, a1), _mm256_add_epi64(a2, a3));
            let mut buf = [0u64; 4];
            _mm256_storeu_si256(buf.as_mut_ptr() as _, sum_v);
            scalar_acc
                .wrapping_add(buf[0])
                .wrapping_add(buf[1])
                .wrapping_add(buf[2])
                .wrapping_add(buf[3])
        }
    }
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
    unsafe fn simd_sum_i64_avx2(vals: &[i64], valid: &[u64], sel: &SelectionMask) -> i64 {
        unsafe {
            simd_sum_u64_avx2(
                core::slice::from_raw_parts(vals.as_ptr() as *const u64, vals.len()),
                valid,
                sel,
            ) as i64
        }
    }
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
    unsafe fn simd_sum_f64_avx2(vals: &[f64], valid: &[u64], sel: &SelectionMask) -> f64 {
        use crate::x86_arch::*;
        unsafe {
            let (mut a0, mut a1, mut a2, mut a3) = (
                _mm256_setzero_pd(),
                _mm256_setzero_pd(),
                _mm256_setzero_pd(),
                _mm256_setzero_pd(),
            );
            let mut scalar_acc = 0.0f64;
            let bit_shifts = _mm256_setr_epi64x(63, 62, 61, 60);
            let zero_pd = _mm256_setzero_pd();
            let nw = sel.words.len().min(valid.len()).min(vals.len().div_ceil(64));
            for (wi, chunk) in vals.chunks(64).enumerate().take(nw) {
                let mut m = sel.words[wi] & valid[wi];
                if m == 0 {
                    continue;
                }
                if m == u64::MAX && chunk.len() == 64 {
                    let p = chunk.as_ptr();
                    for g in 0..4 {
                        let base = g * 16;
                        a0 = _mm256_add_pd(a0, _mm256_loadu_pd(p.add(base)));
                        a1 = _mm256_add_pd(a1, _mm256_loadu_pd(p.add(base + 4)));
                        a2 = _mm256_add_pd(a2, _mm256_loadu_pd(p.add(base + 8)));
                        a3 = _mm256_add_pd(a3, _mm256_loadu_pd(p.add(base + 12)));
                    }
                } else if chunk.len() == 64 && m.count_ones() >= 12 {
                    let p = chunk.as_ptr();
                    let mut rem = m;
                    let mut k = 0usize;
                    while rem != 0 {
                        let nib0 = rem & 0xF;
                        if nib0 != 0 {
                            let v = _mm256_loadu_pd(p.add(k * 4));
                            let mv = _mm256_sllv_epi64(_mm256_set1_epi64x(nib0 as i64), bit_shifts);
                            let masked = _mm256_blendv_pd(zero_pd, v, _mm256_castsi256_pd(mv));
                            a0 = _mm256_add_pd(a0, masked);
                        }
                        let nib1 = (rem >> 4) & 0xF;
                        if nib1 != 0 {
                            let v = _mm256_loadu_pd(p.add((k + 1) * 4));
                            let mv = _mm256_sllv_epi64(_mm256_set1_epi64x(nib1 as i64), bit_shifts);
                            let masked = _mm256_blendv_pd(zero_pd, v, _mm256_castsi256_pd(mv));
                            a1 = _mm256_add_pd(a1, masked);
                        }
                        rem >>= 8;
                        k += 2;
                    }
                } else {
                    while m != 0 {
                        let bi = m.trailing_zeros() as usize;
                        m &= m.wrapping_sub(1);
                        scalar_acc += chunk[bi];
                    }
                }
            }
            let sum_v = _mm256_add_pd(_mm256_add_pd(a0, a1), _mm256_add_pd(a2, a3));
            let mut buf = [0.0f64; 4];
            _mm256_storeu_pd(buf.as_mut_ptr(), sum_v);
            scalar_acc + buf[0] + buf[1] + buf[2] + buf[3]
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
macro_rules! def_avx512_cmp_fns {
    ($fn_cmp:ident, $fn_btw:ident, $ty:ty, $setup1:expr, $step1:expr, $setup2:expr, $step2:expr) => {
        #[target_feature(enable = "avx512f,bmi1,bmi2,lzcnt,popcnt")]
        unsafe fn $fn_cmp<const OP: u8>(
            vals: &[$ty],
            valid: &[u64],
            thr: $ty,
            sel: &mut SelectionMask,
        ) {
            use crate::x86_arch::*;
            unsafe {
                let st = $setup1(thr);
                def_x86_cmp_word_loop!(vals, valid, sel, 8, |p| $step1(p, st), |v| eval_ord::<
                    $ty,
                    OP,
                >(
                    v, thr
                ));
            }
        }
        #[target_feature(enable = "avx512f,bmi1,bmi2,lzcnt,popcnt")]
        unsafe fn $fn_btw(vals: &[$ty], valid: &[u64], lo: $ty, hi: $ty, sel: &mut SelectionMask) {
            use crate::x86_arch::*;
            unsafe {
                let st = $setup2(lo, hi);
                def_x86_cmp_word_loop!(vals, valid, sel, 8, |p| $step2(p, st), |v| v >= lo
                    && v <= hi);
            }
        }
    };
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
def_avx512_cmp_fns!(
    simd_i64_cmp_avx512,
    simd_i64_between_avx512,
    i64,
    |thr: i64| _mm512_set1_epi64(thr),
    |p: *const i64, vt| {
        let v = _mm512_loadu_si512(p as _);
        u64::from(match OP {
            OP_GT => _mm512_cmpgt_epi64_mask(v, vt),
            OP_GE => !_mm512_cmpgt_epi64_mask(vt, v),
            OP_LT => _mm512_cmpgt_epi64_mask(vt, v),
            OP_LE => !_mm512_cmpgt_epi64_mask(v, vt),
            OP_EQ => _mm512_cmpeq_epi64_mask(v, vt),
            _ => !_mm512_cmpeq_epi64_mask(v, vt),
        })
    },
    |lo: i64, hi: i64| (_mm512_set1_epi64(lo), _mm512_set1_epi64(hi)),
    |p: *const i64, (v_lo, v_hi)| {
        let v = _mm512_loadu_si512(p as _);
        u64::from(!(_mm512_cmpgt_epi64_mask(v_lo, v) | _mm512_cmpgt_epi64_mask(v, v_hi)))
    }
);

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
def_avx512_cmp_fns!(
    simd_u64_cmp_avx512,
    simd_u64_between_avx512,
    u64,
    |thr: u64| _mm512_set1_epi64(thr as i64),
    |p: *const u64, vt| {
        let v = _mm512_loadu_si512(p as _);
        u64::from(match OP {
            OP_GT => _mm512_cmpgt_epu64_mask(v, vt),
            OP_GE => !_mm512_cmpgt_epu64_mask(vt, v),
            OP_LT => _mm512_cmpgt_epu64_mask(vt, v),
            OP_LE => !_mm512_cmpgt_epu64_mask(v, vt),
            OP_EQ => _mm512_cmpeq_epu64_mask(v, vt),
            _ => !_mm512_cmpeq_epu64_mask(v, vt),
        })
    },
    |lo: u64, hi: u64| (_mm512_set1_epi64(lo as i64), _mm512_set1_epi64(hi as i64)),
    |p: *const u64, (v_lo, v_hi)| {
        let v = _mm512_loadu_si512(p as _);
        u64::from(!(_mm512_cmpgt_epu64_mask(v_lo, v) | _mm512_cmpgt_epu64_mask(v, v_hi)))
    }
);

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
def_avx512_cmp_fns!(
    simd_f64_cmp_avx512,
    simd_f64_between_avx512,
    f64,
    |thr: f64| _mm512_set1_pd(thr),
    |p: *const f64, vt| {
        let v = _mm512_loadu_pd(p);
        u64::from(match OP {
            OP_GT => _mm512_cmp_pd_mask::<_CMP_GT_OQ>(v, vt),
            OP_GE => _mm512_cmp_pd_mask::<_CMP_GE_OQ>(v, vt),
            OP_LT => _mm512_cmp_pd_mask::<_CMP_LT_OQ>(v, vt),
            OP_LE => _mm512_cmp_pd_mask::<_CMP_LE_OQ>(v, vt),
            OP_EQ => _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(v, vt),
            _ => _mm512_cmp_pd_mask::<_CMP_NEQ_UQ>(v, vt),
        })
    },
    |lo: f64, hi: f64| (_mm512_set1_pd(lo), _mm512_set1_pd(hi)),
    |p: *const f64, (v_lo, v_hi)| {
        let v = _mm512_loadu_pd(p);
        let m0 = _mm512_cmp_pd_mask::<_CMP_GE_OQ>(v, v_lo);
        u64::from(_mm512_mask_cmp_pd_mask::<_CMP_LE_OQ>(m0, v, v_hi))
    }
);

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx512bw")]
unsafe fn simd_dict_eq_avx512(
    codes: &[u16],
    valid: &[u64],
    target: u16,
    negate: bool,
    sel: &mut SelectionMask,
) {
    use crate::x86_arch::*;
    unsafe {
        let tgt = _mm512_set1_epi16(target as i16);
        let nw = sel.words.len().min(valid.len());
        for (wi, chunk) in codes.chunks(64).enumerate().take(nw) {
            let cur = sel.words[wi] & valid[wi];
            if cur == 0 {
                sel.words[wi] = 0;
                continue;
            }
            let (mut m, mut i) = (0u64, 0usize);
            while i + 32 <= chunk.len() {
                m |= u64::from(_mm512_cmpeq_epi16_mask(
                    _mm512_loadu_si512(chunk.as_ptr().add(i) as _),
                    tgt,
                )) << i;
                i += 32;
            }
            while i < chunk.len() {
                m |= u64::from(chunk[i] == target) << i;
                i += 1;
            }
            sel.words[wi] = cur & if negate { !m } else { m };
        }
        sel.trim_tail();
    }
}

#[inline]
fn scalar_sum_int<T: Copy>(
    vals: &[T],
    valid: &[u64],
    sel: &SelectionMask,
    mut acc: T,
    add: impl Fn(T, T) -> T,
) -> T {
    let nw = sel
        .words
        .len()
        .min(valid.len())
        .min(vals.len().div_ceil(64));
    for (wi, chunk) in vals.chunks(64).enumerate().take(nw) {
        let w = sel.words[wi] & valid[wi];
        if w == u64::MAX && chunk.len() == 64 {
            for &x in chunk {
                acc = add(acc, x);
            }
        } else {
            let mut m = w;
            while m != 0 {
                let bi = m.trailing_zeros() as usize;
                m &= m.wrapping_sub(1);
                acc = add(acc, chunk[bi]);
            }
        }
    }
    acc
}

#[inline]
fn scalar_sum_f64(vals: &[f64], valid: &[u64], sel: &SelectionMask) -> f64 {
    let mut acc = 0.0f64;
    let nw = sel
        .words
        .len()
        .min(valid.len())
        .min(vals.len().div_ceil(64));
    for (wi, chunk) in vals.chunks(64).enumerate().take(nw) {
        let mut m = sel.words[wi] & valid[wi];
        while m != 0 {
            let bi = m.trailing_zeros() as usize;
            m &= m.wrapping_sub(1);
            acc += chunk[bi];
        }
    }
    acc
}

#[inline]
fn scalar_minmax_ord<T: Ord + Copy>(
    vals: &[T],
    valid: &[u64],
    sel: &SelectionMask,
) -> Option<(T, T)> {
    let mut out: Option<(T, T)> = None;
    let nw = sel
        .words
        .len()
        .min(valid.len())
        .min(vals.len().div_ceil(64));
    for (wi, chunk) in vals.chunks(64).enumerate().take(nw) {
        let mut m = sel.words[wi] & valid[wi];
        while m != 0 {
            let bi = m.trailing_zeros() as usize;
            m &= m.wrapping_sub(1);
            let v = chunk[bi];
            out = Some(match out {
                Some((lo, hi)) => (lo.min(v), hi.max(v)),
                None => (v, v),
            });
        }
    }
    out
}

#[inline]
fn scalar_minmax_f64(vals: &[f64], valid: &[u64], sel: &SelectionMask) -> Option<(f64, f64)> {
    let (mut lo, mut hi, mut any) = (f64::INFINITY, f64::NEG_INFINITY, false);
    let nw = sel
        .words
        .len()
        .min(valid.len())
        .min(vals.len().div_ceil(64));
    for (wi, chunk) in vals.chunks(64).enumerate().take(nw) {
        let mut m = sel.words[wi] & valid[wi];
        while m != 0 {
            let bi = m.trailing_zeros() as usize;
            m &= m.wrapping_sub(1);
            let v = chunk[bi];
            if !v.is_nan() {
                lo = lo.min(v);
                hi = hi.max(v);
                any = true;
            }
        }
    }
    any.then_some((lo, hi))
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx512f,bmi1,bmi2,lzcnt,popcnt")]
unsafe fn simd_sum_u64_avx512(vals: &[u64], valid: &[u64], sel: &SelectionMask) -> u64 {
    use crate::x86_arch::*;
    unsafe {
        let mut acc_v = _mm512_setzero_si512();
        let nw = sel
            .words
            .len()
            .min(valid.len())
            .min(vals.len().div_ceil(64));
        for (wi, chunk) in vals.chunks(64).enumerate().take(nw) {
            let w = sel.words[wi] & valid[wi];
            if w == 0 {
                continue;
            }
            if chunk.len() == 64 {
                let p = chunk.as_ptr() as *const __m512i;
                if w == u64::MAX {
                    let mut acc1 = _mm512_setzero_si512();
                    for k in (0..8usize).step_by(2) {
                        acc_v = _mm512_add_epi64(acc_v, _mm512_loadu_si512(p.add(k) as _));
                        acc1 = _mm512_add_epi64(acc1, _mm512_loadu_si512(p.add(k + 1) as _));
                    }
                    acc_v = _mm512_add_epi64(acc_v, acc1);
                } else {
                    for k in 0..8usize {
                        let k8 = ((w >> (k * 8)) & 0xFF) as u8;
                        if k8 != 0 {
                            acc_v = _mm512_add_epi64(
                                acc_v,
                                _mm512_maskz_loadu_epi64(k8, p.add(k) as _),
                            );
                        }
                    }
                }
            } else {
                let (mut m, mut s) = (w, 0u64);
                while m != 0 {
                    let bi = m.trailing_zeros() as usize;
                    m &= m.wrapping_sub(1);
                    s = s.wrapping_add(chunk[bi]);
                }
                acc_v = _mm512_add_epi64(acc_v, _mm512_set_epi64(0, 0, 0, 0, 0, 0, 0, s as i64));
            }
        }
        _mm512_reduce_add_epi64(acc_v) as u64
    }
}
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx512f,bmi1,bmi2,lzcnt,popcnt")]
unsafe fn simd_sum_i64_avx512(vals: &[i64], valid: &[u64], sel: &SelectionMask) -> i64 {
    unsafe {
        simd_sum_u64_avx512(
            core::slice::from_raw_parts(vals.as_ptr() as *const u64, vals.len()),
            valid,
            sel,
        ) as i64
    }
}
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx512f,bmi1,bmi2,lzcnt,popcnt")]
unsafe fn simd_sum_f64_avx512(vals: &[f64], valid: &[u64], sel: &SelectionMask) -> f64 {
    use crate::x86_arch::*;
    unsafe {
        let (mut acc_v, mut scalar_acc) = (_mm512_setzero_pd(), 0.0f64);
        let nw = sel
            .words
            .len()
            .min(valid.len())
            .min(vals.len().div_ceil(64));
        for (wi, chunk) in vals.chunks(64).enumerate().take(nw) {
            let w = sel.words[wi] & valid[wi];
            if w == 0 {
                continue;
            }
            if chunk.len() == 64 {
                let p = chunk.as_ptr();
                if w == u64::MAX {
                    let mut acc1 = _mm512_setzero_pd();
                    for k in (0..8usize).step_by(2) {
                        acc_v = _mm512_add_pd(acc_v, _mm512_loadu_pd(p.add(k * 8)));
                        acc1 = _mm512_add_pd(acc1, _mm512_loadu_pd(p.add((k + 1) * 8)));
                    }
                    acc_v = _mm512_add_pd(acc_v, acc1);
                } else {
                    for k in 0..8usize {
                        let k8 = ((w >> (k * 8)) & 0xFF) as u8;
                        if k8 != 0 {
                            acc_v = _mm512_add_pd(acc_v, _mm512_maskz_loadu_pd(k8, p.add(k * 8)));
                        }
                    }
                }
            } else {
                let mut m = w;
                while m != 0 {
                    let bi = m.trailing_zeros() as usize;
                    m &= m.wrapping_sub(1);
                    scalar_acc += chunk[bi];
                }
            }
        }
        scalar_acc + _mm512_reduce_add_pd(acc_v)
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
macro_rules! def_avx512_minmax_int {
    ($name:ident, $ty:ty, $init_lo:expr, $init_hi:expr, $vmin:ident, $vmax:ident, $rmin:ident, $rmax:ident) => {
        #[target_feature(enable = "avx512f,bmi1,bmi2,lzcnt,popcnt")]
        unsafe fn $name(vals: &[$ty], valid: &[u64], sel: &SelectionMask) -> Option<($ty, $ty)> {
            use crate::x86_arch::*;
            unsafe {
                let (mut vmin, mut vmax, mut any) = (
                    _mm512_set1_epi64($init_lo as i64),
                    _mm512_set1_epi64($init_hi as i64),
                    false,
                );
                let (mut slo, mut shi) = ($init_lo, $init_hi);
                let nw = sel
                    .words
                    .len()
                    .min(valid.len())
                    .min(vals.len().div_ceil(64));
                for (wi, chunk) in vals.chunks(64).enumerate().take(nw) {
                    let w = sel.words[wi] & valid[wi];
                    if w == 0 {
                        continue;
                    }
                    any = true;
                    if chunk.len() == 64 {
                        let p = chunk.as_ptr() as *const __m512i;
                        if w == u64::MAX {
                            for k in 0..8usize {
                                let v = _mm512_loadu_si512(p.add(k) as _);
                                vmin = $vmin(vmin, v);
                                vmax = $vmax(vmax, v);
                            }
                        } else {
                            for k in 0..8usize {
                                let k8 = ((w >> (k * 8)) & 0xFF) as u8;
                                if k8 != 0 {
                                    vmin = $vmin(
                                        vmin,
                                        _mm512_mask_loadu_epi64(vmin, k8, p.add(k) as _),
                                    );
                                    vmax = $vmax(
                                        vmax,
                                        _mm512_mask_loadu_epi64(vmax, k8, p.add(k) as _),
                                    );
                                }
                            }
                        }
                    } else {
                        let mut m = w;
                        while m != 0 {
                            let bi = m.trailing_zeros() as usize;
                            m &= m.wrapping_sub(1);
                            slo = slo.min(chunk[bi]);
                            shi = shi.max(chunk[bi]);
                        }
                    }
                }
                any.then(|| (($rmin(vmin) as $ty).min(slo), ($rmax(vmax) as $ty).max(shi)))
            }
        }
    };
}
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
def_avx512_minmax_int!(
    simd_minmax_u64_avx512,
    u64,
    u64::MAX,
    u64::MIN,
    _mm512_min_epu64,
    _mm512_max_epu64,
    _mm512_reduce_min_epu64,
    _mm512_reduce_max_epu64
);
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
def_avx512_minmax_int!(
    simd_minmax_i64_avx512,
    i64,
    i64::MAX,
    i64::MIN,
    _mm512_min_epi64,
    _mm512_max_epi64,
    _mm512_reduce_min_epi64,
    _mm512_reduce_max_epi64
);

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx512f,bmi1,bmi2,lzcnt,popcnt")]
unsafe fn simd_minmax_f64_avx512(
    vals: &[f64],
    valid: &[u64],
    sel: &SelectionMask,
) -> Option<(f64, f64)> {
    use crate::x86_arch::*;
    unsafe {
        let (mut vmin, mut vmax) = (
            _mm512_set1_pd(f64::INFINITY),
            _mm512_set1_pd(f64::NEG_INFINITY),
        );
        let (mut slo, mut shi, mut any) = (f64::INFINITY, f64::NEG_INFINITY, false);
        let nw = sel
            .words
            .len()
            .min(valid.len())
            .min(vals.len().div_ceil(64));
        for (wi, chunk) in vals.chunks(64).enumerate().take(nw) {
            let w = sel.words[wi] & valid[wi];
            if w == 0 {
                continue;
            }
            if chunk.len() == 64 {
                let p = chunk.as_ptr();
                for k in 0..8usize {
                    let k8 = ((w >> (k * 8)) & 0xFF) as u8;
                    if k8 != 0 {
                        let v = _mm512_mask_loadu_pd(_mm512_set1_pd(f64::NAN), k8, p.add(k * 8));
                        let non_nan = _mm512_mask_cmp_pd_mask::<_CMP_ORD_Q>(k8, v, v);
                        if non_nan != 0 {
                            any = true;
                            vmin = _mm512_mask_min_pd(vmin, non_nan, vmin, v);
                            vmax = _mm512_mask_max_pd(vmax, non_nan, vmax, v);
                        }
                    }
                }
            } else {
                let mut m = w;
                while m != 0 {
                    let bi = m.trailing_zeros() as usize;
                    m &= m.wrapping_sub(1);
                    let v = chunk[bi];
                    if !v.is_nan() {
                        slo = slo.min(v);
                        shi = shi.max(v);
                        any = true;
                    }
                }
            }
        }
        if !any {
            return None;
        }
        let (mut lb, mut hb) = ([f64::INFINITY; 8], [f64::NEG_INFINITY; 8]);
        _mm512_storeu_pd(lb.as_mut_ptr(), vmin);
        _mm512_storeu_pd(hb.as_mut_ptr(), vmax);
        for &v in &lb {
            slo = slo.min(v);
        }
        for &v in &hb {
            shi = shi.max(v);
        }
        Some((slo, shi))
    }
}

#[inline]
fn collect_64_simd<T: Copy>(vals: &[T], valid: &[u64], sel: &SelectionMask, out: &mut Vec<T>) {
    const {
        assert!(core::mem::size_of::<T>() == 8 && core::mem::align_of::<T>() == 8);
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if vals.len() >= 8 && crate::detect::avx512f() && crate::detect::bmi2_popcnt() {
        unsafe { simd_collect_64_avx512(vals, valid, sel, out) };
        return;
    }
    #[cfg(all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ))]
    if crate::detect::bmi2_popcnt() {
        #[target_feature(enable = "bmi1,bmi2,lzcnt,popcnt")]
        unsafe fn collect_bmi<T: Copy>(
            vals: &[T],
            valid: &[u64],
            sel: &SelectionMask,
            out: &mut Vec<T>,
        ) {
            let nw = sel
                .words
                .len()
                .min(valid.len())
                .min(vals.len().div_ceil(64));
            let mut total_add = 0usize;
            for (wi, chunk) in vals.chunks(64).enumerate().take(nw) {
                let mut w = sel.words[wi] & valid[wi];
                if chunk.len() < 64 {
                    w &= tail_mask(chunk.len());
                }
                total_add += w.count_ones() as usize;
            }
            if total_add == 0 {
                return;
            }
            let base_len = out.len();
            out.reserve(total_add);
            unsafe {
                let mut dst = out.as_mut_ptr().add(base_len);
                for (wi, chunk) in vals.chunks(64).enumerate().take(nw) {
                    let mut m = sel.words[wi] & valid[wi];
                    if chunk.len() < 64 {
                        m &= tail_mask(chunk.len());
                    }
                    let src = chunk.as_ptr();
                    while m != 0 {
                        let bi = m.trailing_zeros() as usize;
                        m &= m.wrapping_sub(1);
                        dst.write(*src.add(bi));
                        dst = dst.add(1);
                    }
                }
                out.set_len(base_len + total_add);
            }
        }
        unsafe { collect_bmi(vals, valid, sel, out) };
        return;
    }
    let nw = sel
        .words
        .len()
        .min(valid.len())
        .min(vals.len().div_ceil(64));
    for (wi, chunk) in vals.chunks(64).enumerate().take(nw) {
        let mut m = sel.words[wi] & valid[wi];
        while m != 0 {
            let bi = m.trailing_zeros() as usize;
            m &= m.wrapping_sub(1);
            crate::bpath_prim::fast_push(out, chunk[bi]);
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx512f,bmi1,bmi2,lzcnt,popcnt")]
unsafe fn simd_collect_64_avx512<T: Copy>(
    vals: &[T],
    valid: &[u64],
    sel: &SelectionMask,
    out: &mut Vec<T>,
) {
    use crate::x86_arch::*;
    unsafe {
        let nw = sel
            .words
            .len()
            .min(valid.len())
            .min(vals.len().div_ceil(64));
        let mut total_add = 0usize;
        for (wi, chunk) in vals.chunks(64).enumerate().take(nw) {
            let mut w = sel.words[wi] & valid[wi];
            if chunk.len() < 64 {
                w &= tail_mask(chunk.len());
            }
            total_add += w.count_ones() as usize;
        }
        if total_add == 0 {
            return;
        }
        let base_len = out.len();
        out.reserve(total_add + 8);
        let mut dst = out.as_mut_ptr().add(base_len) as *mut u64;
        for (wi, chunk) in vals.chunks(64).enumerate().take(nw) {
            let mut w = sel.words[wi] & valid[wi];
            if w == 0 {
                continue;
            }
            if chunk.len() == 64 {
                let p = chunk.as_ptr() as *const __m512i;
                for k in 0..8usize {
                    let k8 = ((w >> (k * 8)) & 0xFF) as u8;
                    if k8 != 0 {
                        _mm512_mask_compressstoreu_epi64(
                            dst as _,
                            k8,
                            _mm512_loadu_si512(p.add(k) as _),
                        );
                        dst = dst.add(k8.count_ones() as usize);
                    }
                }
            } else {
                w &= tail_mask(chunk.len());
                while w != 0 {
                    let bi = w.trailing_zeros() as usize;
                    w &= w.wrapping_sub(1);
                    (dst as *mut T).write(chunk[bi]);
                    dst = dst.add(1);
                }
            }
        }
        out.set_len(base_len + total_add);
    }
}

pub(crate) fn filter_1bit_words(
    words_bytes: &[u8],
    target_bit: bool,
    negate: bool,
    valid: Option<&[u64]>,
    sel: &mut SelectionMask,
) {
    let invert = target_bit == negate;
    let chunks = words_bytes.as_chunks::<8>().0;
    let nw = sel.words.len().min(chunks.len());
    for (wi, (sel_w, c)) in sel.words[..nw].iter_mut().zip(&chunks[..nw]).enumerate() {
        let mut w = u64::from_le_bytes(*c);
        if invert {
            w = !w;
        }
        if let Some(v) = valid {
            w &= v[wi];
        }
        *sel_w &= w;
    }
    sel.trim_tail();
}

#[inline(always)]
fn compress_even_u64(mut x: u64) -> u64 {
    x &= 0x5555_5555_5555_5555;
    x = (x | (x >> 1)) & 0x3333_3333_3333_3333;
    x = (x | (x >> 2)) & 0x0F0F_0F0F_0F0F_0F0F;
    x = (x | (x >> 4)) & 0x00FF_00FF_00FF_00FF;
    x = (x | (x >> 8)) & 0x0000_FFFF_0000_FFFF;
    (x | (x >> 16)) & 0xFFFF_FFFF
}

#[inline(always)]
fn compress_nibble_msb(w: u64) -> u64 {
    let x = (w >> 3) & 0x1111_1111_1111_1111;
    let y = (x | (x >> 3)) & 0x0303_0303_0303_0303;
    let z = (y | (y >> 6)) & 0x000F_000F_000F_000F;
    let t = (z | (z >> 12)) & 0x0000_00FF_0000_00FF;
    (t | (t >> 24)) & 0xFFFF
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn filter_subbyte_words(
    words_bytes: &[u8],
    n_rows: usize,
    word_bytes: usize,
    negate: bool,
    valid: Option<&[u64]>,
    sel: &mut SelectionMask,
    full_word: impl Fn(&[u8]) -> u64,
    tail_elem: impl Fn(usize) -> bool,
) {
    let nw = sel.words.len().min(n_rows.div_ceil(64));
    for wi in 0..nw {
        let cur = match valid {
            Some(v) => sel.words[wi] & v[wi],
            None => sel.words[wi],
        };
        if cur == 0 {
            sel.words[wi] = 0;
            continue;
        }
        let byte_off = wi * word_bytes;
        let m = if byte_off + word_bytes <= words_bytes.len() {
            full_word(&words_bytes[byte_off..byte_off + word_bytes])
        } else {
            let (mut acc, base) = (0u64, wi << 6);
            for bi in 0..(n_rows - base).min(64) {
                if tail_elem(base + bi) {
                    acc |= 1u64 << bi;
                }
            }
            acc
        };
        sel.words[wi] = cur & if negate { !m } else { m };
    }
    sel.trim_tail();
}

pub(crate) fn filter_2bit_words(
    words_bytes: &[u8],
    n_rows: usize,
    target: u8,
    negate: bool,
    valid: Option<&[u64]>,
    sel: &mut SelectionMask,
) {
    let t = target & 3;
    let tgt_lo = u64::from(t) * 0x5555_5555_5555_5555;
    filter_subbyte_words(
        words_bytes,
        n_rows,
        16,
        negate,
        valid,
        sel,
        |w| {
            let eq = |off: usize| {
                let x = u64::from_le_bytes(w[off..off + 8].try_into().unwrap()) ^ tgt_lo;
                compress_even_u64(!((x | (x >> 1)) & 0x5555_5555_5555_5555) & 0x5555_5555_5555_5555)
            };
            eq(0) | (eq(8) << 32)
        },
        |r| ((words_bytes[r >> 2] >> ((r & 3) * 2)) & 3) == t,
    );
}

pub(crate) fn filter_4bit_words(
    words_bytes: &[u8],
    n_rows: usize,
    target: u8,
    negate: bool,
    valid: Option<&[u64]>,
    sel: &mut SelectionMask,
) {
    let t = target & 0xF;
    let tgt = u64::from(t) * 0x1111_1111_1111_1111;
    filter_subbyte_words(
        words_bytes,
        n_rows,
        32,
        negate,
        valid,
        sel,
        |w| {
            let mut acc = 0u64;
            for q in 0..4usize {
                let x = u64::from_le_bytes(w[q * 8..q * 8 + 8].try_into().unwrap()) ^ tgt;
                acc |= compress_nibble_msb(
                    x.wrapping_sub(0x1111_1111_1111_1111) & !x & 0x8888_8888_8888_8888,
                ) << (q * 16);
            }
            acc
        },
        |r| ((words_bytes[r >> 1] >> ((r & 1) * 4)) & 0xF) == t,
    );
}

pub(crate) fn filter_u8_codes(
    codes: &[u8],
    target: u8,
    negate: bool,
    valid: Option<&[u64]>,
    sel: &mut SelectionMask,
) {
    crate::dispatch_arch! {
        avx512(codes.len() >= 64) => unsafe { simd_u8_eq_avx512(codes, target, negate, valid, sel) },
        avx2(codes.len() >= 32) => unsafe { simd_u8_eq_avx2(codes, target, negate, valid, sel) },
        scalar => {
            let nw = sel.words.len();
            for (wi, chunk) in codes.chunks(64).enumerate().take(nw) {
                let cur = match valid { Some(v) => sel.words[wi] & v[wi], None => sel.words[wi] };
                if cur == 0 { sel.words[wi] = 0; continue; }
                let mut m = 0u64;
                for (bi, &c) in chunk.iter().enumerate() { m |= u64::from((c == target) ^ negate) << bi; }
                sel.words[wi] = cur & m;
            }
            sel.trim_tail();
        }
    }
}

crate::x86_sse2! {
    #[target_feature(enable = "avx2")]
    unsafe fn simd_u8_eq_avx2(codes: &[u8], target: u8, negate: bool, valid: Option<&[u64]>, sel: &mut SelectionMask) {
        use crate::x86_arch::*;
        unsafe {
            let tgt = _mm256_set1_epi8(target as i8);
            let nw = sel.words.len();
            for (wi, chunk) in codes.chunks(64).enumerate().take(nw) {
                let cur = match valid { Some(v) => sel.words[wi] & v[wi], None => sel.words[wi] };
                if cur == 0 { sel.words[wi] = 0; continue; }
                let mut m = if chunk.len() == 64 {
                    u64::from(_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_loadu_si256(chunk.as_ptr() as _), tgt)) as u32)
                        | (u64::from(_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_loadu_si256(chunk.as_ptr().add(32) as _), tgt)) as u32) << 32)
                } else {
                    let (mut tmp, mut i) = (0u64, 0usize);
                    if chunk.len() >= 32 {
                        tmp = u64::from(_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_loadu_si256(chunk.as_ptr() as _), tgt)) as u32);
                        i = 32;
                    }
                    while i < chunk.len() { tmp |= u64::from(chunk[i] == target) << i; i += 1; }
                    tmp
                };
                if negate { m = !m; }
                sel.words[wi] = cur & m;
            }
            sel.trim_tail();
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx512bw")]
unsafe fn simd_u8_eq_avx512(
    codes: &[u8],
    target: u8,
    negate: bool,
    valid: Option<&[u64]>,
    sel: &mut SelectionMask,
) {
    use crate::x86_arch::*;
    unsafe {
        let tgt = _mm512_set1_epi8(target as i8);
        let nw = sel.words.len();
        for (wi, chunk) in codes.chunks(64).enumerate().take(nw) {
            let cur = match valid {
                Some(v) => sel.words[wi] & v[wi],
                None => sel.words[wi],
            };
            if cur == 0 {
                sel.words[wi] = 0;
                continue;
            }
            let mut m = if chunk.len() == 64 {
                _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(chunk.as_ptr() as _), tgt)
            } else {
                let mut tmp = 0u64;
                for (bi, &c) in chunk.iter().enumerate() {
                    tmp |= u64::from(c == target) << bi;
                }
                tmp
            };
            if negate {
                m = !m;
            }
            sel.words[wi] = cur & m;
        }
        sel.trim_tail();
    }
}

#[cfg(test)]
mod csa64_quorum_tests {
    use super::*;

    #[test]
    fn selection_mask_quorum_and_violations_match_scalar_across_tiles() {
        for &n_rows in &[0usize, 1, 63, 64, 65, 513, 16_500] {
            let m_preds = 11usize;
            let mut preds = Vec::with_capacity(m_preds);
            for p in 0..m_preds {
                let mut sm = SelectionMask::none(n_rows);
                for r in 0..n_rows {
                    if ((r.wrapping_mul(17) ^ p.wrapping_mul(31)) % (p + 2)) == 0 {
                        sm.set(r);
                    }
                }
                preds.push(sm);
            }
            let mut active = SelectionMask::none(n_rows);
            for r in 0..n_rows {
                if (r % 3) != 1 {
                    active.set(r);
                }
            }
            let refs: Vec<&SelectionMask> = preds.iter().collect();

            for min_k in [0usize, 1, 3, 6, 11, 12] {
                let got_all = SelectionMask::quorum_at_least(&refs, min_k, None);
                let got_act = SelectionMask::quorum_at_least(&refs, min_k, Some(&active));
                let mut exp_all = SelectionMask::none(n_rows);
                let mut exp_act = SelectionMask::none(n_rows);
                for r in 0..n_rows {
                    let hits = preds.iter().filter(|pm| pm.is_set(r)).count();
                    if hits >= min_k {
                        exp_all.set(r);
                        if active.is_set(r) {
                            exp_act.set(r);
                        }
                    }
                }
                assert_eq!(got_all, exp_all, "n_rows={n_rows} min_k={min_k}");
                assert_eq!(got_act, exp_act, "n_rows={n_rows} min_k={min_k} active");
            }

            for max_v in [0u32, 1, 4, 10, 11] {
                let got_v = SelectionMask::at_most_violations(&refs, max_v, Some(&active));
                let mut exp_v = SelectionMask::none(n_rows);
                for r in 0..n_rows {
                    if active.is_set(r) {
                        let v = preds.iter().filter(|pm| pm.is_set(r)).count() as u32;
                        if v <= max_v {
                            exp_v.set(r);
                        }
                    }
                }
                assert_eq!(got_v, exp_v, "n_rows={n_rows} max_v={max_v}");
            }
        }
    }
}
