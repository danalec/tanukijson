// SPDX-License-Identifier: Apache-2.0

//! `JsonMask`: row-pattern nibble-cover SIMD prefilter, OR-of-ANDs branch evaluator, `decides` settlement, and `line_cut`.
use super::ngram::JsonSig512;
use super::prefilter::{
    JSON_PREFILTER_RANK, count_newlines_simd, memchr_byte, memchr_newline, memrchr_newline,
};
use std::vec::Vec;
crate::x86_sse2! { use {crate::detect, crate::x86_arch::__m256i as Avx2M256i}; }

/// Default newline-aligned chunk size (`256 KiB`) for parallel line scanning in
/// [`crate::pool::global_pool`].
pub const DEFAULT_PAR_CHUNK_BYTES: usize = 256 * 1024;

/// A matching line yielded by [`JsonMask::for_each_matching_line_with_options`] or
/// [`JsonMask::par_for_each_matching_line_with_options`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LineMatch<'a> {
    /// Trimmed line bytes (excluding trailing `\r`/`\n` and leading spaces/tabs).
    pub line: &'a [u8],
    /// Byte offset of the matched pattern inside `line`.
    pub match_offset: usize,
    /// Absolute byte offset of `line[0]` inside the input buffer.
    pub byte_offset: usize,
    /// 1-based line number inside the input buffer when line counting was requested.
    pub line_number: Option<usize>,
}

/// Result of single-pass fused document prefilter probing ([`JsonMask::probe_doc_reject`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DocProbeOutcome {
    /// Neither the mask nor the guard byte (`\`) appeared anywhere in the buffer: safe to reject.
    Rejectable,
    /// The mask matched the buffer (cannot reject via this mask).
    Matched,
    /// The guard byte (`\`) appeared in the buffer (cannot soundly reject without parsing escapes).
    HasGuardByte,
}

#[inline(always)]
const fn is_doc_prefilter_byte(b: u8) -> bool {
    b >= 0x21
        && b != 0x7F
        && !matches!(
            b,
            b',' | b'{' | b'}' | b'[' | b']' | b':' | b'"' | b'/' | b'=' | b'\\'
        )
}

/// Returns `true` when `literal` contains no structural JSON/JSONC punctuation
/// (`, { } [ ] : " / =`), no backslash (`\`), and no ASCII whitespace or control bytes
/// that could be synthesized or altered by JSONC stripping or minification.
#[inline]
pub fn is_doc_prefilter_literal(literal: &[u8]) -> bool {
    !literal.is_empty() && literal.len() <= 256 && literal.iter().all(|&b| is_doc_prefilter_byte(b))
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ByteClass(pub [u64; 4]);
impl ByteClass {
    pub const fn empty() -> Self {
        Self([0; 4])
    }
    pub const fn ascii_digit() -> Self {
        Self::range(b'0', b'9')
    }
    pub const fn ascii_lower() -> Self {
        Self::range(b'a', b'z')
    }
    pub const fn ascii_upper() -> Self {
        Self::range(b'A', b'Z')
    }
    pub const fn ascii_alnum() -> Self {
        Self::ascii_digit()
            .union(&Self::ascii_upper())
            .union(&Self::ascii_lower())
    }
    pub const fn byte(b: u8) -> Self {
        Self::from_bytes(&[b])
    }
    pub const fn range(lo: u8, hi: u8) -> Self {
        let (mut w, mut b) = ([0u64; 4], lo as u16);
        while lo <= hi && b <= hi as u16 {
            w[(b >> 6) as usize] |= 1u64 << (b & 63);
            b += 1;
        }
        Self(w)
    }
    pub const fn from_bytes(bytes: &[u8]) -> Self {
        let (mut w, mut i) = ([0u64; 4], 0);
        while i < bytes.len() {
            let u = bytes[i];
            w[(u >> 6) as usize] |= 1u64 << (u & 63);
            i += 1;
        }
        Self(w)
    }
    pub const fn union(&self, o: &Self) -> Self {
        Self([
            self.0[0] | o.0[0],
            self.0[1] | o.0[1],
            self.0[2] | o.0[2],
            self.0[3] | o.0[3],
        ])
    }
    #[inline(always)]
    pub const fn contains(&self, b: u8) -> bool {
        (self.0[(b >> 6) as usize] & (1u64 << (b & 63))) != 0
    }
    pub const fn count(&self) -> u32 {
        self.0[0].count_ones()
            + self.0[1].count_ones()
            + self.0[2].count_ones()
            + self.0[3].count_ones()
    }
    pub const fn single_byte(&self) -> Option<u8> {
        if self.count() != 1 {
            return None;
        }
        let mut w = 0;
        while w < 4 {
            if self.0[w] != 0 {
                return Some((w * 64 + self.0[w].trailing_zeros() as usize) as u8);
            }
            w += 1;
        }
        None
    }
}
pub fn compile_nibble_cover(class: &ByteClass) -> Option<([u8; 16], [u8; 16])> {
    let (mut lo, mut hi, mut rows, mut n_rows) = ([0u8; 16], [0u8; 16], [0u16; 8], 0usize);
    for (h, hi_slot) in hi.iter_mut().enumerate() {
        let row_mask = (0..16usize)
            .filter(|&l| class.contains(((h << 4) | l) as u8))
            .fold(0u16, |m, l| m | (1u16 << l));
        if row_mask == 0 {
            continue;
        }
        let plane = match rows[..n_rows].iter().position(|&r| r == row_mask) {
            Some(idx) => idx,
            None if n_rows == 8 => return None,
            None => {
                rows[n_rows] = row_mask;
                n_rows += 1;
                n_rows - 1
            }
        };
        let bit = 1u8 << plane;
        *hi_slot |= bit;
        lo.iter_mut().enumerate().for_each(|(l, s)| {
            if (row_mask & (1u16 << l)) != 0 {
                *s |= bit;
            }
        });
    }
    Some((lo, hi))
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MaskBranch {
    pub singles: Vec<(u8, u8)>,
    pub classes: Vec<(u8, [u8; 16], [u8; 16])>,
    pub scalar_terms: Vec<(u8, ByteClass)>,
    pub width: usize,
}
impl MaskBranch {
    pub fn literal(bytes: &[u8]) -> Option<Self> {
        if bytes.is_empty() || bytes.len() > 256 {
            return None;
        }
        let mut singles: Vec<(u8, u8)> = bytes
            .iter()
            .enumerate()
            .map(|(i, &b)| (i as u8, b))
            .collect();
        singles.sort_by_key(|&(_, b)| (JSON_PREFILTER_RANK[b as usize], b));
        Some(Self {
            singles,
            classes: Vec::new(),
            scalar_terms: Vec::new(),
            width: bytes.len(),
        })
    }
    /// Compile prefix-monotonic numeric `ByteClass` branches for `key_prefix` (`"k":`).
    ///
    /// Under `assume_plain_integers == false`, ONLY `Gt`/`Ge` on `bound >= 0` and
    /// `Lt`/`Le` on `bound < 0` are permitted, emitting non-deciding (`false`) branches
    /// with bounded `.`/`e`/`E` fallbacks so sci/float notations have zero false negatives.
    /// Trailing delimiters (`ByteClass::from_bytes(b",} \t\r\n")`) are emitted ONLY on
    /// exact-width terminal branches, never on unbounded prefix branches.
    pub fn numeric_range_branches(
        key_prefix: &[u8],
        op: NumericRangeOp,
        bound: i64,
        assume_plain_integers: bool,
    ) -> Option<(Vec<Self>, bool)> {
        if key_prefix.is_empty() {
            return None;
        }
        let (is_neg, abs_min_u64): (bool, u64) = match op {
            NumericRangeOp::Gt | NumericRangeOp::Ge => {
                if bound < 0 {
                    return None;
                }
                let min_v = if op == NumericRangeOp::Gt {
                    u64::try_from(bound).ok()?.checked_add(1)?
                } else {
                    if bound == 0 {
                        return None;
                    }
                    bound as u64
                };
                (false, min_v)
            }
            NumericRangeOp::Lt | NumericRangeOp::Le => {
                if bound >= 0 {
                    return None;
                }
                let abs_b = bound.unsigned_abs();
                let abs_min = if op == NumericRangeOp::Lt {
                    if assume_plain_integers {
                        abs_b.checked_add(1)?
                    } else {
                        abs_b
                    }
                } else {
                    abs_b
                };
                (true, abs_min)
            }
        };
        let mut pfx = key_prefix.to_vec();
        if is_neg {
            pfx.push(b'-');
        }
        let digits_str = abs_min_u64.to_string();
        let digs = digits_str.as_bytes();
        let l = digs.len();
        if l > 12 || pfx.len() + l + 3 > 256 {
            return None;
        }
        let pfx_classes: Vec<ByteClass> = pfx.iter().map(|&b| ByteClass::byte(b)).collect();
        let delim = if assume_plain_integers {
            ByteClass::from_bytes(b",} \t\r\n")
        } else {
            ByteClass::from_bytes(b",} \t\r\n.eE")
        };
        let mut out = Vec::new();
        // 1. Unbounded prefix branch: `pfx` + `[1-9]` + `[0-9]{L}` (value >= 10^L, NO trailing delim).
        let mut over = pfx_classes.clone();
        over.push(ByteClass::range(b'1', b'9'));
        over.resize(over.len() + l, ByteClass::ascii_digit());
        out.push(Self::from_classes(&over)?);
        // 2. Exact-width L-digit branches with trailing delimiter on terminal position only.
        for k in 0..l {
            let dk = digs[k];
            let lo = if k + 1 == l { dk } else { dk + 1 };
            if lo > b'9' {
                continue;
            }
            let mut br = pfx_classes.clone();
            for &prev in &digs[..k] {
                br.push(ByteClass::byte(prev));
            }
            br.push(ByteClass::range(lo, b'9'));
            br.resize(br.len() + (l - 1 - k), ByteClass::ascii_digit());
            br.push(delim);
            out.push(Self::from_classes(&br)?);
        }
        // 3. Under `assume_plain_integers == false`, add bounded `.`/`e`/`E` fallbacks for 1..L-1 digits.
        let decides = assume_plain_integers;
        if !assume_plain_integers {
            let dot_exp = ByteClass::from_bytes(b".eE");
            for pd in 1..l {
                let mut fb = pfx_classes.clone();
                fb.push(if pd == 1 {
                    ByteClass::ascii_digit()
                } else {
                    ByteClass::range(b'1', b'9')
                });
                fb.resize(fb.len() + (pd - 1), ByteClass::ascii_digit());
                fb.push(dot_exp);
                out.push(Self::from_classes(&fb)?);
            }
            // Also catch `0.` / `0e` when l == 1 (`min_val >= 1` allows `0.5e3` or `0.5 > 0`).
            if l == 1 {
                let mut fb0 = pfx_classes.clone();
                fb0.push(ByteClass::byte(b'0'));
                fb0.push(dot_exp);
                out.push(Self::from_classes(&fb0)?);
            }
        }
        Some((out, decides))
    }
    pub fn from_classes(terms: &[ByteClass]) -> Option<Self> {
        if terms.is_empty() || terms.len() > 256 {
            return None;
        }
        let (mut singles, mut classes, mut scalar_terms) = (Vec::new(), Vec::new(), Vec::new());
        for (i, cls) in terms.iter().enumerate() {
            let s = i as u8;
            if let Some(b) = cls.single_byte() {
                singles.push((s, b));
            } else if cls.count() == 0 {
                return None;
            } else if let Some((lo, hi)) = compile_nibble_cover(cls) {
                classes.push((s, lo, hi));
            } else {
                scalar_terms.push((s, *cls));
            }
        }
        singles.sort_by_key(|&(shift, b)| (JSON_PREFILTER_RANK[b as usize], shift));
        Some(Self {
            singles,
            classes,
            scalar_terms,
            width: terms.len(),
        })
    }
    fn is_valid(&self) -> bool {
        (1..=256).contains(&self.width)
            && self.singles.iter().all(|&(s, _)| (s as usize) < self.width)
            && self
                .classes
                .iter()
                .all(|&(s, _, _)| (s as usize) < self.width)
            && self
                .scalar_terms
                .iter()
                .all(|&(s, _)| (s as usize) < self.width)
    }
    fn eval_scalar_at(&self, hay: &[u8], pos: usize) -> bool {
        self.width > 0
            && hay.len().checked_sub(pos).is_some_and(|r| r >= self.width)
            && self
                .singles
                .iter()
                .all(|&(s, b)| hay[pos + s as usize] == b)
            && self.classes.iter().all(|&(s, ref lo, ref hi)| {
                let c = hay[pos + s as usize];
                (lo[(c & 0x0F) as usize] & hi[(c >> 4) as usize]) != 0
            })
            && self
                .scalar_terms
                .iter()
                .all(|&(s, ref cls)| cls.contains(hay[pos + s as usize]))
    }
}
#[allow(dead_code)]
#[inline(always)]
unsafe fn filter_scalar_terms(b: &MaskBranch, ptr: *const u8, mut acc: u64) -> u64 {
    if !b.scalar_terms.is_empty() && acc != 0 {
        let mut m = acc;
        while m != 0 {
            let lane = m.trailing_zeros() as usize;
            if b.scalar_terms
                .iter()
                .any(|&(shift, ref cls)| !cls.contains(unsafe { *ptr.add(lane + shift as usize) }))
            {
                acc &= !(1u64 << lane);
            }
            m &= m.wrapping_sub(1);
        }
    }
    acc
}
#[allow(unused_macros)]
macro_rules! eval_branch_16x4 {
    ($self:expr, $ptr:expr, $ones:expr, $load4:expr, $eq:expr, $and:expr, $is_zero:expr, $chk_nib:expr, $mm:expr) => {{
        let mut out = 0u64;
        unsafe {
            'branch: for b in &$self.branches {
                let mut a = [$ones; 4];
                for (idx, &(shift, byte)) in b.singles.iter().enumerate() {
                    let vs = $load4($ptr.add(shift as usize));
                    (0..4).for_each(|c| a[c] = $and(a[c], $eq(vs[c], byte)));
                    if idx >= 1 && $is_zero(&a) {
                        continue 'branch;
                    }
                }
                if b.singles.len() == 1 && !b.classes.is_empty() && $is_zero(&a) {
                    continue 'branch;
                }
                for &(shift, ref lo, ref hi) in &b.classes {
                    $chk_nib($load4($ptr.add(shift as usize)), lo, hi, &mut a);
                    if $is_zero(&a) {
                        continue 'branch;
                    }
                }
                out |= filter_scalar_terms(b, $ptr, $mm(a));
            }
        }
        out
    }};
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SharedBigramArm {
    pair_off: usize,
    b0: u8,
    b1: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SharedBigram23 {
    count: u8,
    arms: [SharedBigramArm; 3],
    max_off: usize,
    has_newline: bool,
}

impl SharedBigram23 {
    fn build(branches: &[MaskBranch]) -> Option<Self> {
        let nb = branches.len();
        if !(2..=3).contains(&nb) {
            return None;
        }
        let mut lits = [[0u8; 256]; 3];
        let mut lens = [0usize; 3];
        let mut has_newline = false;
        for (j, b) in branches.iter().enumerate() {
            if !b.classes.is_empty()
                || !b.scalar_terms.is_empty()
                || b.singles.len() != b.width
                || b.width < 2
            {
                return None;
            }
            lens[j] = b.width;
            for &(s, byte) in &b.singles {
                lits[j][s as usize] = byte;
                if byte == b'\n' {
                    has_newline = true;
                }
            }
        }
        let mut arms = [SharedBigramArm {
            pair_off: 0,
            b0: 0,
            b1: 0,
        }; 3];
        let mut max_off = 0usize;
        for j in 0..nb {
            let lit = &lits[j][..lens[j]];
            // Compute longest prefix/suffix shared with any sibling branch so we prefer
            // discriminating value bigrams (e.g., `ro`/`fa`/`cr` in `"status":"error|fatal|critical"`)
            // over ubiquitous shared key prefixes like `"status":"`.
            let mut max_shared_pfx = 0usize;
            let mut max_shared_sfx = 0usize;
            for k in 0..nb {
                if k == j {
                    continue;
                }
                let other = &lits[k][..lens[k]];
                let p = lit
                    .iter()
                    .zip(other.iter())
                    .take_while(|(a, b)| a == b)
                    .count();
                let s = lit
                    .iter()
                    .rev()
                    .zip(other.iter().rev())
                    .take_while(|(a, b)| a == b)
                    .count();
                max_shared_pfx = max_shared_pfx.max(p);
                max_shared_sfx = max_shared_sfx.max(s);
            }
            // In JSON `"key":"value"`, prefer bigrams after `:` (value portion) over key bytes.
            let colon_pos = lit.iter().position(|&b| b == b':');
            let sfx_start = lit.len().saturating_sub(max_shared_sfx);
            let mut best_d = 0usize;
            let mut best_score = (u8::MAX, u8::MAX, u16::MAX, u8::MAX);
            for d in 0..lit.len() - 1 {
                let in_shared = u8::from(d + 1 < max_shared_pfx || d >= sfx_start);
                let in_key = u8::from(colon_pos.is_some_and(|c| d <= c));
                let r0 = JSON_PREFILTER_RANK[lit[d] as usize];
                let r1 = JSON_PREFILTER_RANK[lit[d + 1] as usize];
                let score = (in_shared, in_key, u16::from(r0) + u16::from(r1), r0.max(r1));
                if score < best_score {
                    best_score = score;
                    best_d = d;
                }
            }
            arms[j] = SharedBigramArm {
                pair_off: best_d,
                b0: lit[best_d],
                b1: lit[best_d + 1],
            };
            max_off = max_off.max(best_d);
        }
        Some(Self {
            count: nb as u8,
            arms,
            max_off,
            has_newline,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JsonMask {
    branches: Vec<MaskBranch>,
    decides: bool,
    min_width: usize,
    max_shift: usize,
    doc_prefilter_eligible: bool,
    shared_bigram: Option<SharedBigram23>,
}
/// Conjunction (`ALL` predicates must hold on a candidate line) of [`JsonMask`]s.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AndMask {
    masks: Vec<JsonMask>,
}
/// Comparison operator for prefix-monotonic numeric [`ByteClass`] range compilation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NumericRangeOp {
    Gt,
    Ge,
    Lt,
    Le,
}
#[allow(unused_macros)]
macro_rules! hoist_branch_2_to_8 {
    ($self:expr, $buf:expr, $on_hit:expr, $limit:expr, $next_min:expr, $zero:expr, $splat:expr, $eval_branch:expr) => {{
        let (nb, mut at) = ($self.branches.len(), 0usize);
        let (mut s0, mut s1, mut k0, mut k1) = ([0usize; 8], [0usize; 8], [$zero; 8], [$zero; 8]);
        for j in 0..nb {
            let b = &$self.branches[j];
            (s0[j], k0[j], s1[j], k1[j]) = (
                b.singles[0].0 as usize,
                $splat(b.singles[0].1 as i8),
                b.singles[1].0 as usize,
                $splat(b.singles[1].1 as i8),
            );
        }
        while at + 64 <= $limit {
            let (p, mut m) = ($buf.as_ptr().add(at), 0u64);
            for j in 0..nb {
                m |= $eval_branch(
                    p,
                    $self.branches.get_unchecked(j),
                    *s0.get_unchecked(j),
                    *k0.get_unchecked(j),
                    *s1.get_unchecked(j),
                    *k1.get_unchecked(j),
                );
            }
            if let Some(h) =
                Self::handle_mask::<FIND_FIRST, FAST_COUNT>($buf, at, m, &mut $next_min, $on_hit)
            {
                return Some(h);
            }
            at = (at + 64).max($next_min);
        }
        at
    }};
}
impl JsonMask {
    pub fn literal(needle: &[u8]) -> Option<Self> {
        Self::from_branches(std::vec![MaskBranch::literal(needle)?], true)
    }
    pub fn any_literal(needles: &[&[u8]]) -> Option<Self> {
        Self::from_branches(
            needles
                .iter()
                .map(|n| MaskBranch::literal(n))
                .collect::<Option<Vec<_>>>()?,
            true,
        )
    }
    /// Compile a numeric comparison (`key_prefix` like `b"\"latency_us\":"`) into a `JsonMask`.
    pub fn numeric_range(
        key_prefix: &[u8],
        op: NumericRangeOp,
        bound: i64,
        assume_plain_integers: bool,
    ) -> Option<Self> {
        let (branches, decides) =
            MaskBranch::numeric_range_branches(key_prefix, op, bound, assume_plain_integers)?;
        Self::from_branches(branches, decides)
    }
    pub fn from_branches(branches: Vec<MaskBranch>, decides: bool) -> Option<Self> {
        if branches.is_empty() || !branches.iter().all(MaskBranch::is_valid) {
            return None;
        }
        let min_width = branches.iter().map(|b| b.width).min().unwrap_or(0);
        let max_shift = branches
            .iter()
            .flat_map(|b| {
                b.singles
                    .iter()
                    .map(|&(s, _)| s as usize)
                    .chain(b.classes.iter().map(|&(s, _, _)| s as usize))
                    .chain(b.scalar_terms.iter().map(|&(s, _)| s as usize))
            })
            .max()
            .unwrap_or(0);
        let doc_prefilter_eligible = branches.iter().all(|b| {
            b.classes.is_empty()
                && b.scalar_terms.is_empty()
                && b.singles.len() == b.width
                && b.width >= 1
                && b.singles
                    .iter()
                    .all(|&(_, byte)| is_doc_prefilter_byte(byte))
        });
        let shared_bigram = SharedBigram23::build(&branches);
        Some(Self {
            branches,
            decides,
            min_width,
            max_shift,
            doc_prefilter_eligible,
            shared_bigram,
        })
    }
    crate::impl_methods!(
        #[inline] pub fn branches(&self) -> &[MaskBranch] => &self.branches;
        #[inline] pub fn decides(&self) -> bool => self.decides;
        #[inline] pub fn min_width(&self) -> usize => self.min_width;
        #[inline] pub fn max_shift(&self) -> usize => self.max_shift;
        /// Returns `true` when every branch is a pure literal free of JSON/JSONC structural
        /// punctuation (`, { } [ ] : " / =`), backslashes, and whitespace/control bytes.
        #[inline] pub fn is_doc_prefilter_eligible(&self) -> bool => self.doc_prefilter_eligible;
    );
    /// Sound document-level Tesla prefilter safe to run **before** `is_jsonc_candidate`,
    /// `strip_jsonc_in_place`, minification, or Stage-1 parsing.
    ///
    /// Runs a single-pass fused SIMD probe checking both the mask and `b'\\'` on the same
    /// loaded registers (zero extra memory reads on AVX-512BW / AVX2). Returns `true` only when
    /// `self.is_doc_prefilter_eligible()`, `self` does not match `data`, AND `data` contains no
    /// `b'\\'` (preventing false negatives on JSON escape sequences such as `\uXXXX` or `\"`).
    #[inline]
    pub fn can_reject_document_before_strip(&self, data: &[u8]) -> bool {
        self.doc_prefilter_eligible
            && self.probe_doc_reject(data, b'\\') == DocProbeOutcome::Rejectable
    }
    /// Single-pass fused probe returning `true` iff `self.matches(hay)` OR `guard_byte` is
    /// present in `hay` (sharing the same SIMD load bus on AVX-512BW and AVX2).
    #[inline]
    pub fn matches_or_has_byte(&self, hay: &[u8], guard_byte: u8) -> bool {
        self.probe_doc_reject(hay, guard_byte) != DocProbeOutcome::Rejectable
    }
    /// Single-pass fused probe returning [`DocProbeOutcome::Rejectable`] iff neither `self` nor
    /// `guard_byte` appears anywhere in `hay`, early-exiting on the first hit of either.
    pub fn probe_doc_reject(&self, hay: &[u8], guard_byte: u8) -> DocProbeOutcome {
        if hay.len() < self.min_width {
            return if memchr_byte(hay, guard_byte).is_some() {
                DocProbeOutcome::HasGuardByte
            } else {
                DocProbeOutcome::Rejectable
            };
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        if detect::avx512bw() && hay.len() >= 64 + self.max_shift {
            if let Some(sb) = self.shared_bigram
                && hay.len() >= 65
            {
                return unsafe {
                    match sb.count {
                        2 => self.probe_doc_shared_avx512::<2>(sb, hay, guard_byte),
                        _ => self.probe_doc_shared_avx512::<3>(sb, hay, guard_byte),
                    }
                };
            }
            if self.branches.len() == 1 {
                let b = &self.branches[0];
                if b.singles.len() >= 2 {
                    return unsafe { self.probe_doc_single_avx512(hay, guard_byte) };
                } else if b.singles.len() == 1 && b.classes.is_empty() && b.scalar_terms.is_empty()
                {
                    return unsafe { self.probe_doc_byte_avx512(hay, b.singles[0].1, guard_byte) };
                }
            }
        }
        #[cfg(all(
            any(target_arch = "x86_64", target_arch = "x86"),
            target_feature = "sse2"
        ))]
        if detect::avx2() && hay.len() >= 64 + self.max_shift {
            if let Some(sb) = self.shared_bigram
                && hay.len() >= 65
            {
                return unsafe {
                    match sb.count {
                        2 => self.probe_doc_shared_avx2::<2>(sb, hay, guard_byte),
                        _ => self.probe_doc_shared_avx2::<3>(sb, hay, guard_byte),
                    }
                };
            }
            if self.branches.len() == 1 && self.branches[0].singles.len() >= 2 {
                return unsafe { self.probe_doc_single_avx2(hay, guard_byte) };
            }
        }
        if self.matches(hay) {
            DocProbeOutcome::Matched
        } else if memchr_byte(hay, guard_byte).is_some() {
            DocProbeOutcome::HasGuardByte
        } else {
            DocProbeOutcome::Rejectable
        }
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    #[target_feature(enable = "avx512f,avx512bw")]
    unsafe fn probe_doc_byte_avx512(
        &self,
        hay: &[u8],
        needle: u8,
        guard_byte: u8,
    ) -> DocProbeOutcome {
        use crate::x86_arch::*;
        let (mut at, len, ptr) = (0usize, hay.len(), hay.as_ptr());
        unsafe {
            let (kn, kg) = (
                _mm512_set1_epi8(needle as i8),
                _mm512_set1_epi8(guard_byte as i8),
            );
            while at + 256 <= len {
                let p = ptr.add(at);
                let v0 = _mm512_loadu_si512(p as _);
                let v1 = _mm512_loadu_si512(p.add(64) as _);
                let v2 = _mm512_loadu_si512(p.add(128) as _);
                let v3 = _mm512_loadu_si512(p.add(192) as _);
                let g = _mm512_cmpeq_epi8_mask(v0, kg)
                    | _mm512_cmpeq_epi8_mask(v1, kg)
                    | _mm512_cmpeq_epi8_mask(v2, kg)
                    | _mm512_cmpeq_epi8_mask(v3, kg);
                let m = _mm512_cmpeq_epi8_mask(v0, kn)
                    | _mm512_cmpeq_epi8_mask(v1, kn)
                    | _mm512_cmpeq_epi8_mask(v2, kn)
                    | _mm512_cmpeq_epi8_mask(v3, kn);
                if (g | m) != 0 {
                    return if g != 0 {
                        DocProbeOutcome::HasGuardByte
                    } else {
                        DocProbeOutcome::Matched
                    };
                }
                at += 256;
            }
            while at + 64 <= len {
                let v = _mm512_loadu_si512(ptr.add(at) as _);
                if _mm512_cmpeq_epi8_mask(v, kg) != 0 {
                    return DocProbeOutcome::HasGuardByte;
                }
                if _mm512_cmpeq_epi8_mask(v, kn) != 0 {
                    return DocProbeOutcome::Matched;
                }
                at += 64;
            }
        }
        for &b in &hay[at..] {
            if b == guard_byte {
                return DocProbeOutcome::HasGuardByte;
            }
            if b == needle {
                return DocProbeOutcome::Matched;
            }
        }
        DocProbeOutcome::Rejectable
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    #[target_feature(enable = "avx512f,avx512bw")]
    unsafe fn probe_doc_single_avx512(&self, hay: &[u8], guard_byte: u8) -> DocProbeOutcome {
        use crate::x86_arch::*;
        let b = &self.branches[0];
        let s0 = b.singles[0].0 as usize;
        let s1 = b.singles[1].0 as usize;
        if s0 > 0 && hay[..s0].contains(&guard_byte) {
            return DocProbeOutcome::HasGuardByte;
        }
        let limit = hay.len() - self.max_shift;
        let mut at = 0usize;
        unsafe {
            let (k0, k1, kg) = (
                _mm512_set1_epi8(b.singles[0].1 as i8),
                _mm512_set1_epi8(b.singles[1].1 as i8),
                _mm512_set1_epi8(guard_byte as i8),
            );
            let step64 = |p: *const u8| -> (u64, u64) {
                let v0 = _mm512_loadu_si512(p.add(s0) as _);
                let v1 = _mm512_loadu_si512(p.add(s1) as _);
                let g = _mm512_cmpeq_epi8_mask(v0, kg);
                let m0 = _mm512_cmpeq_epi8_mask(v0, k0);
                let m = _mm512_mask_cmpeq_epi8_mask(m0, v1, k1);
                (m, g)
            };
            while at + 256 <= limit {
                let p = hay.as_ptr().add(at);
                let (m0, g0) = step64(p);
                let (m1, g1) = step64(p.add(64));
                let (m2, g2) = step64(p.add(128));
                let (m3, g3) = step64(p.add(192));
                if (m0 | m1 | m2 | m3 | g0 | g1 | g2 | g3) == 0 {
                    at += 256;
                    continue;
                }
                if (g0 | g1 | g2 | g3) != 0 {
                    return DocProbeOutcome::HasGuardByte;
                }
                for (off, mut m) in [(0, m0), (64, m1), (128, m2), (192, m3)] {
                    while m != 0 {
                        let lane = m.trailing_zeros() as usize;
                        if b.eval_scalar_at(hay, at + off + lane) {
                            return DocProbeOutcome::Matched;
                        }
                        m &= m.wrapping_sub(1);
                    }
                }
                at += 256;
            }
            while at + 64 <= limit {
                let p = hay.as_ptr().add(at);
                let (mut m, g) = step64(p);
                if g != 0 {
                    return DocProbeOutcome::HasGuardByte;
                }
                while m != 0 {
                    let lane = m.trailing_zeros() as usize;
                    if b.eval_scalar_at(hay, at + lane) {
                        return DocProbeOutcome::Matched;
                    }
                    m &= m.wrapping_sub(1);
                }
                at += 64;
            }
        }
        if memchr_byte(&hay[at + s0..], guard_byte).is_some() {
            return DocProbeOutcome::HasGuardByte;
        }
        let end = hay.len().checked_sub(self.min_width).map_or(0, |v| v + 1);
        for pos in at..end {
            if b.eval_scalar_at(hay, pos) {
                return DocProbeOutcome::Matched;
            }
        }
        DocProbeOutcome::Rejectable
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    #[target_feature(enable = "avx512f,avx512bw")]
    unsafe fn probe_doc_shared_avx512<const N_ARMS: usize>(
        &self,
        sb: SharedBigram23,
        hay: &[u8],
        guard_byte: u8,
    ) -> DocProbeOutcome {
        use crate::x86_arch::*;
        let scan_limit = hay.len() - 1;
        let mut at = 0usize;
        let ptr = hay.as_ptr();
        unsafe {
            let (k0_0, k0_1) = (
                _mm512_set1_epi8(sb.arms[0].b0 as i8),
                _mm512_set1_epi8(sb.arms[0].b1 as i8),
            );
            let (k1_0, k1_1) = (
                _mm512_set1_epi8(sb.arms[1].b0 as i8),
                _mm512_set1_epi8(sb.arms[1].b1 as i8),
            );
            let (k2_0, k2_1) = if N_ARMS == 3 {
                (
                    _mm512_set1_epi8(sb.arms[2].b0 as i8),
                    _mm512_set1_epi8(sb.arms[2].b1 as i8),
                )
            } else {
                (_mm512_setzero_si512(), _mm512_setzero_si512())
            };
            let kg = _mm512_set1_epi8(guard_byte as i8);
            let step64 = |p: *const u8| -> (u64, u64) {
                let v0 = _mm512_loadu_si512(p as _);
                let v1 = _mm512_loadu_si512(p.add(1) as _);
                let g = _mm512_cmpeq_epi8_mask(v0, kg);
                let mut m = (_mm512_cmpeq_epi8_mask(v0, k0_0) & _mm512_cmpeq_epi8_mask(v1, k0_1))
                    | (_mm512_cmpeq_epi8_mask(v0, k1_0) & _mm512_cmpeq_epi8_mask(v1, k1_1));
                if N_ARMS == 3 {
                    m |= _mm512_cmpeq_epi8_mask(v0, k2_0) & _mm512_cmpeq_epi8_mask(v1, k2_1);
                }
                (m, g)
            };
            let confirm_any = |base: usize, mut m: u64| -> bool {
                while m != 0 {
                    let cand = base + m.trailing_zeros() as usize;
                    let b0 = *ptr.add(cand);
                    let b1 = *ptr.add(cand + 1);
                    for k in 0..N_ARMS {
                        let arm = sb.arms[k];
                        if b0 == arm.b0
                            && b1 == arm.b1
                            && cand >= arm.pair_off
                            && self.branches[k].eval_scalar_at(hay, cand - arm.pair_off)
                        {
                            return true;
                        }
                    }
                    m &= m.wrapping_sub(1);
                }
                false
            };
            while at + 128 <= scan_limit {
                let p = ptr.add(at);
                let (ma, ga) = step64(p);
                let (mb, gb) = step64(p.add(64));
                if (ma | mb | ga | gb) == 0 {
                    at += 128;
                    continue;
                }
                if (ga | gb) != 0 {
                    return DocProbeOutcome::HasGuardByte;
                }
                if (ma != 0 && confirm_any(at, ma)) || (mb != 0 && confirm_any(at + 64, mb)) {
                    return DocProbeOutcome::Matched;
                }
                at += 128;
            }
            while at + 64 <= scan_limit {
                let p = ptr.add(at);
                let (m, g) = step64(p);
                if g != 0 {
                    return DocProbeOutcome::HasGuardByte;
                }
                if m != 0 && confirm_any(at, m) {
                    return DocProbeOutcome::Matched;
                }
                at += 64;
            }
        }
        if memchr_byte(&hay[at..], guard_byte).is_some() {
            return DocProbeOutcome::HasGuardByte;
        }
        let tail_start = at.saturating_sub(sb.max_off);
        let end = hay.len().checked_sub(self.min_width).map_or(0, |v| v + 1);
        for pos in tail_start..end {
            if self.eval_scalar_at(hay, pos) {
                return DocProbeOutcome::Matched;
            }
        }
        DocProbeOutcome::Rejectable
    }
    crate::x86_sse2! {
    #[target_feature(enable = "avx2")]
    unsafe fn probe_doc_single_avx2(&self, hay: &[u8], guard_byte: u8) -> DocProbeOutcome {
        use crate::x86_arch::*;
        let b = &self.branches[0];
        let s0 = b.singles[0].0 as usize;
        let s1 = b.singles[1].0 as usize;
        if s0 > 0 && hay[..s0].contains(&guard_byte) {
            return DocProbeOutcome::HasGuardByte;
        }
        let limit = hay.len() - self.max_shift;
        let mut at = 0usize;
        unsafe {
            let (k0, k1, kg) = (
                _mm256_set1_epi8(b.singles[0].1 as i8),
                _mm256_set1_epi8(b.singles[1].1 as i8),
                _mm256_set1_epi8(guard_byte as i8),
            );
            while at + 64 <= limit {
                let p = hay.as_ptr().add(at);
                let v0a = _mm256_loadu_si256(p.add(s0) as _);
                let v1a = _mm256_loadu_si256(p.add(s1) as _);
                let v0b = _mm256_loadu_si256(p.add(s0 + 32) as _);
                let v1b = _mm256_loadu_si256(p.add(s1 + 32) as _);
                let ga = _mm256_cmpeq_epi8(v0a, kg);
                let gb = _mm256_cmpeq_epi8(v0b, kg);
                let ma = _mm256_and_si256(_mm256_cmpeq_epi8(v0a, k0), _mm256_cmpeq_epi8(v1a, k1));
                let mb = _mm256_and_si256(_mm256_cmpeq_epi8(v0b, k0), _mm256_cmpeq_epi8(v1b, k1));
                let comb = _mm256_or_si256(_mm256_or_si256(ga, gb), _mm256_or_si256(ma, mb));
                if _mm256_testz_si256(comb, comb) == 1 {
                    at += 64;
                    continue;
                }
                let g = _mm256_or_si256(ga, gb);
                if _mm256_testz_si256(g, g) == 0 {
                    return DocProbeOutcome::HasGuardByte;
                }
                let mut m = (_mm256_movemask_epi8(ma) as u32 as u64)
                    | ((_mm256_movemask_epi8(mb) as u32 as u64) << 32);
                while m != 0 {
                    let lane = m.trailing_zeros() as usize;
                    if b.eval_scalar_at(hay, at + lane) {
                        return DocProbeOutcome::Matched;
                    }
                    m &= m.wrapping_sub(1);
                }
                at += 64;
            }
        }
        if memchr_byte(&hay[at + s0..], guard_byte).is_some() {
            return DocProbeOutcome::HasGuardByte;
        }
        let end = hay.len().checked_sub(self.min_width).map_or(0, |v| v + 1);
        for pos in at..end {
            if b.eval_scalar_at(hay, pos) {
                return DocProbeOutcome::Matched;
            }
        }
        DocProbeOutcome::Rejectable
    }
    #[target_feature(enable = "avx2")]
    unsafe fn probe_doc_shared_avx2<const N_ARMS: usize>(
        &self,
        sb: SharedBigram23,
        hay: &[u8],
        guard_byte: u8,
    ) -> DocProbeOutcome {
        use crate::x86_arch::*;
        let scan_limit = hay.len() - 1;
        let mut at = 0usize;
        let ptr = hay.as_ptr();
        unsafe {
            let (k0_0, k0_1) = (
                _mm256_set1_epi8(sb.arms[0].b0 as i8),
                _mm256_set1_epi8(sb.arms[0].b1 as i8),
            );
            let (k1_0, k1_1) = (
                _mm256_set1_epi8(sb.arms[1].b0 as i8),
                _mm256_set1_epi8(sb.arms[1].b1 as i8),
            );
            let (k2_0, k2_1) = if N_ARMS == 3 {
                (
                    _mm256_set1_epi8(sb.arms[2].b0 as i8),
                    _mm256_set1_epi8(sb.arms[2].b1 as i8),
                )
            } else {
                (_mm256_setzero_si256(), _mm256_setzero_si256())
            };
            let kg = _mm256_set1_epi8(guard_byte as i8);
            let eval32 = |p: *const u8| -> (Avx2M256i, Avx2M256i) {
                let v0 = _mm256_loadu_si256(p as _);
                let v1 = _mm256_loadu_si256(p.add(1) as _);
                let g = _mm256_cmpeq_epi8(v0, kg);
                let mut o = _mm256_or_si256(
                    _mm256_and_si256(_mm256_cmpeq_epi8(v0, k0_0), _mm256_cmpeq_epi8(v1, k0_1)),
                    _mm256_and_si256(_mm256_cmpeq_epi8(v0, k1_0), _mm256_cmpeq_epi8(v1, k1_1)),
                );
                if N_ARMS == 3 {
                    o = _mm256_or_si256(
                        o,
                        _mm256_and_si256(_mm256_cmpeq_epi8(v0, k2_0), _mm256_cmpeq_epi8(v1, k2_1)),
                    );
                }
                (o, g)
            };
            while at + 64 <= scan_limit {
                let p = ptr.add(at);
                let (lo, ga) = eval32(p);
                let (hi, gb) = eval32(p.add(32));
                let comb = _mm256_or_si256(_mm256_or_si256(lo, hi), _mm256_or_si256(ga, gb));
                if _mm256_testz_si256(comb, comb) == 1 {
                    at += 64;
                    continue;
                }
                let g = _mm256_or_si256(ga, gb);
                if _mm256_testz_si256(g, g) == 0 {
                    return DocProbeOutcome::HasGuardByte;
                }
                let mut m = (_mm256_movemask_epi8(lo) as u32 as u64)
                    | ((_mm256_movemask_epi8(hi) as u32 as u64) << 32);
                while m != 0 {
                    let cand = at + m.trailing_zeros() as usize;
                    let b0 = *ptr.add(cand);
                    let b1 = *ptr.add(cand + 1);
                    for k in 0..N_ARMS {
                        let arm = sb.arms[k];
                        if b0 == arm.b0
                            && b1 == arm.b1
                            && cand >= arm.pair_off
                            && self.branches[k].eval_scalar_at(hay, cand - arm.pair_off)
                        {
                            return DocProbeOutcome::Matched;
                        }
                    }
                    m &= m.wrapping_sub(1);
                }
                at += 64;
            }
        }
        if memchr_byte(&hay[at..], guard_byte).is_some() {
            return DocProbeOutcome::HasGuardByte;
        }
        let tail_start = at.saturating_sub(sb.max_off);
        let end = hay.len().checked_sub(self.min_width).map_or(0, |v| v + 1);
        for pos in tail_start..end {
            if self.eval_scalar_at(hay, pos) {
                return DocProbeOutcome::Matched;
            }
        }
        DocProbeOutcome::Rejectable
    }
    }
    pub fn to_query_sigs512(&self) -> Option<Vec<JsonSig512>> {
        if self.branches.is_empty() {
            return None;
        }
        let (mut out, mut singles, mut run) = (
            Vec::with_capacity(self.branches.len()),
            [(0u8, 0u8); 256],
            [0u8; 256],
        );
        for b in &self.branches {
            let n = b.singles.len();
            if !(4..=256).contains(&n) {
                return None;
            }
            singles[..n].copy_from_slice(&b.singles);
            singles[..n].sort_unstable_by_key(|&(s, _)| s);
            let (mut sig, mut rlen, mut prev) = (JsonSig512::default(), 0usize, None::<u8>);
            for &(shift, byte) in &singles[..n] {
                if let Some(p) = prev
                    && shift != p.wrapping_add(1)
                {
                    run[..rlen].windows(4).for_each(|w| sig.insert_ngram(w));
                    rlen = 0;
                }
                run[rlen] = byte;
                rlen += 1;
                prev = Some(shift);
            }
            run[..rlen].windows(4).for_each(|w| sig.insert_ngram(w));
            if sig.is_zero() {
                return None;
            }
            out.push(sig);
        }
        Some(out)
    }
    pub fn eval_scalar_at(&self, hay: &[u8], pos: usize) -> bool {
        self.branches.iter().any(|b| b.eval_scalar_at(hay, pos))
    }
    pub fn find_first(&self, hay: &[u8]) -> Option<usize> {
        if self.branches.len() == 1 {
            let b = &self.branches[0];
            if b.singles.len() == 1 && b.classes.is_empty() && b.scalar_terms.is_empty() {
                return memchr_byte(hay, b.singles[0].1);
            }
        }
        self.scan_buf::<true, false>(hay, &mut |_, _| false)
    }
    pub fn matches(&self, hay: &[u8]) -> bool {
        self.find_first(hay).is_some()
    }
    /// # Safety
    /// Caller must ensure `avx512bw` is available and `ptr` is readable for `[0, 64 + max_shift)`.
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    #[target_feature(enable = "avx512f,avx512bw")]
    pub unsafe fn eval_block64_avx512(&self, ptr: *const u8) -> u64 {
        self.branches.iter().fold(0u64, |o, b| {
            o | unsafe { Self::eval_branch_rest_avx512(b, ptr, u64::MAX, 0) }
        })
    }
    /// # Safety
    /// Caller must ensure `avx2` is available and `ptr` is readable for `[0, 64 + max_shift)`.
    #[cfg(all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ))]
    #[target_feature(enable = "avx2")]
    pub unsafe fn eval_block64_avx2(&self, ptr: *const u8) -> u64 {
        let all = crate::x86_arch::_mm256_set1_epi8(-1);
        self.branches.iter().fold(0u64, |o, b| {
            o | unsafe { Self::eval_branch_rest_avx2(b, ptr, all, all, 0) }
        })
    }
    /// # Safety
    /// Caller must ensure `ssse3` + `sse4.1` are available and `ptr` is readable for `[0, 64 + max_shift)`.
    #[cfg(all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ))]
    #[target_feature(enable = "ssse3,sse4.1")]
    pub unsafe fn eval_block64_sse42(&self, ptr: *const u8) -> u64 {
        use crate::x86_arch::*;
        let (nib, zero) = (_mm_set1_epi8(0x0F), _mm_setzero_si128());
        eval_branch_16x4!(
            self,
            ptr,
            _mm_set1_epi8(-1),
            |p: *const u8| [
                _mm_loadu_si128(p as _),
                _mm_loadu_si128(p.add(16) as _),
                _mm_loadu_si128(p.add(32) as _),
                _mm_loadu_si128(p.add(48) as _)
            ],
            |v, b| _mm_cmpeq_epi8(v, _mm_set1_epi8(b as i8)),
            |acc, m| _mm_and_si128(acc, m),
            |a: &[__m128i; 4]| _mm_testz_si128(
                _mm_or_si128(_mm_or_si128(a[0], a[1]), _mm_or_si128(a[2], a[3])),
                _mm_set1_epi8(-1)
            ) == 1,
            |vs: [__m128i; 4], lo: &[u8; 16], hi: &[u8; 16], a: &mut [__m128i; 4]| {
                let (lt, ht) = (
                    _mm_loadu_si128(lo.as_ptr() as _),
                    _mm_loadu_si128(hi.as_ptr() as _),
                );
                for (ai, &v) in a.iter_mut().zip(&vs) {
                    let m = _mm_and_si128(
                        _mm_shuffle_epi8(lt, _mm_and_si128(v, nib)),
                        _mm_shuffle_epi8(ht, _mm_and_si128(_mm_srli_epi16(v, 4), nib)),
                    );
                    *ai = _mm_andnot_si128(_mm_cmpeq_epi8(m, zero), *ai);
                }
            },
            |a: [__m128i; 4]| crate::json_scan::fold4(
                _mm_movemask_epi8(a[0]) as u16,
                _mm_movemask_epi8(a[1]) as u16,
                _mm_movemask_epi8(a[2]) as u16,
                _mm_movemask_epi8(a[3]) as u16
            )
        )
    }
    /// # Safety
    /// Caller must ensure `neon` is available and `ptr` is readable for `[0, 64 + max_shift)`.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    pub unsafe fn eval_block64_neon(&self, ptr: *const u8) -> u64 {
        use core::arch::aarch64::*;
        let nib = unsafe { vdupq_n_u8(0x0F) };
        eval_branch_16x4!(
            self,
            ptr,
            vdupq_n_u8(0xFF),
            |p: *const u8| {
                let x = vld4q_u8(p);
                [x.0, x.1, x.2, x.3]
            },
            |v, b| vceqq_u8(v, vdupq_n_u8(b)),
            |acc, m| vandq_u8(acc, m),
            |a: &[uint8x16_t; 4]| vmaxvq_u8(vorrq_u8(vorrq_u8(a[0], a[1]), vorrq_u8(a[2], a[3])))
                == 0,
            |vs: [uint8x16_t; 4], lo: &[u8; 16], hi: &[u8; 16], a: &mut [uint8x16_t; 4]| {
                let (lt, ht) = (vld1q_u8(lo.as_ptr()), vld1q_u8(hi.as_ptr()));
                for (ai, &v) in a.iter_mut().zip(&vs) {
                    *ai = vandq_u8(
                        *ai,
                        vtstq_u8(
                            vqtbl1q_u8(lt, vandq_u8(v, nib)),
                            vqtbl1q_u8(ht, vshrq_n_u8::<4>(v)),
                        ),
                    );
                }
            },
            |a: [uint8x16_t; 4]| crate::json_scan::neon_movemask_bulk(a[0], a[1], a[2], a[3])
        )
    }
    /// # Safety
    /// Caller must ensure `ptr` is readable for `[0, 64 + max_shift)`.
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    pub unsafe fn eval_block64_wasm(&self, ptr: *const u8) -> u64 {
        use core::arch::wasm32::*;
        let (nib, zero) = (u8x16_splat(0x0F), u8x16_splat(0));
        eval_branch_16x4!(
            self,
            ptr,
            u8x16_splat(0xFF),
            |p: *const u8| [
                v128_load(p as _),
                v128_load(p.add(16) as _),
                v128_load(p.add(32) as _),
                v128_load(p.add(48) as _)
            ],
            |v, b| u8x16_eq(v, u8x16_splat(b)),
            |acc, m| v128_and(acc, m),
            |a: &[v128; 4]| !v128_any_true(v128_or(v128_or(a[0], a[1]), v128_or(a[2], a[3]))),
            |vs: [v128; 4], lo: &[u8; 16], hi: &[u8; 16], a: &mut [v128; 4]| {
                let (lt, ht) = (v128_load(lo.as_ptr() as _), v128_load(hi.as_ptr() as _));
                for (ai, &v) in a.iter_mut().zip(&vs) {
                    let m = v128_and(
                        u8x16_swizzle(lt, v128_and(v, nib)),
                        u8x16_swizzle(ht, u8x16_shr(v, 4)),
                    );
                    *ai = v128_andnot(*ai, u8x16_eq(m, zero));
                }
            },
            |a: [v128; 4]| crate::json_scan::fold4(
                u8x16_bitmask(a[0]),
                u8x16_bitmask(a[1]),
                u8x16_bitmask(a[2]),
                u8x16_bitmask(a[3])
            )
        )
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    #[target_feature(enable = "avx512f,avx512bw")]
    #[inline]
    unsafe fn eval_branch_rest_avx512(
        b: &MaskBranch,
        ptr: *const u8,
        mut acc: u64,
        start_single: usize,
    ) -> u64 {
        use crate::x86_arch::*;
        unsafe {
            for &(shift, byte) in b.singles.get_unchecked(start_single..) {
                acc &= _mm512_cmpeq_epi8_mask(
                    _mm512_loadu_si512(ptr.add(shift as usize) as _),
                    _mm512_set1_epi8(byte as i8),
                );
                if acc == 0 {
                    return 0;
                }
            }
            if !b.classes.is_empty() {
                let nib = _mm512_set1_epi8(0x0F);
                for &(shift, ref lo, ref hi) in &b.classes {
                    let (v, lt, ht) = (
                        _mm512_loadu_si512(ptr.add(shift as usize) as _),
                        _mm512_broadcast_i32x4(_mm_loadu_si128(lo.as_ptr() as _)),
                        _mm512_broadcast_i32x4(_mm_loadu_si128(hi.as_ptr() as _)),
                    );
                    acc &= _mm512_test_epi8_mask(
                        _mm512_shuffle_epi8(lt, _mm512_and_si512(v, nib)),
                        _mm512_shuffle_epi8(ht, _mm512_and_si512(_mm512_srli_epi16(v, 4), nib)),
                    );
                    if acc == 0 {
                        return 0;
                    }
                }
            }
            filter_scalar_terms(b, ptr, acc)
        }
    }
    crate::x86_sse2! {
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn eval_branch_rest_avx2(b: &MaskBranch, ptr: *const u8, mut alo: Avx2M256i, mut ahi: Avx2M256i, start_single: usize) -> u64 {
        use crate::x86_arch::*;
        unsafe {
            for (idx, &(shift, byte)) in b.singles.get_unchecked(start_single..).iter().enumerate() {
                let (p, k) = (ptr.add(shift as usize), _mm256_set1_epi8(byte as i8));
                alo = _mm256_and_si256(alo, _mm256_cmpeq_epi8(_mm256_loadu_si256(p as _), k));
                ahi = _mm256_and_si256(ahi, _mm256_cmpeq_epi8(_mm256_loadu_si256(p.add(32) as _), k));
                if (start_single > 0 || idx >= 1) && _mm256_testz_si256(_mm256_or_si256(alo, ahi), _mm256_set1_epi8(-1)) == 1 { return 0; }
            }
            if b.singles.len() == 1 && !b.classes.is_empty() && _mm256_testz_si256(_mm256_or_si256(alo, ahi), _mm256_set1_epi8(-1)) == 1 { return 0; }
            if !b.classes.is_empty() {
                let (nib, zero) = (_mm256_set1_epi8(0x0F), _mm256_setzero_si256());
                for &(shift, ref lo, ref hi) in &b.classes {
                    let (p, lt, ht) = (ptr.add(shift as usize), _mm256_broadcastsi128_si256(_mm_loadu_si128(lo.as_ptr() as _)), _mm256_broadcastsi128_si256(_mm_loadu_si128(hi.as_ptr() as _)));
                    let chk = |v: Avx2M256i, a: Avx2M256i| _mm256_andnot_si256(_mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(lt, _mm256_and_si256(v, nib)), _mm256_shuffle_epi8(ht, _mm256_and_si256(_mm256_srli_epi16(v, 4), nib))), zero), a);
                    alo = chk(_mm256_loadu_si256(p as _), alo);
                    ahi = chk(_mm256_loadu_si256(p.add(32) as _), ahi);
                    let o = _mm256_or_si256(alo, ahi);
                    if _mm256_testz_si256(o, o) == 1 { return 0; }
                }
            }
            filter_scalar_terms(b, ptr, (_mm256_movemask_epi8(alo) as u32 as u64) | ((_mm256_movemask_epi8(ahi) as u32 as u64) << 32))
        }
    }
    }
    #[inline]
    pub fn for_each_matching_line<F: FnMut(&[u8], usize)>(&self, buf: &[u8], mut on_line: F) {
        self.scan_buf::<false, false>(buf, &mut |line, hit| {
            on_line(line, hit);
            true
        });
    }
    #[inline]
    pub fn count_decided_lines(&self, buf: &[u8]) -> usize {
        let mut count = 0usize;
        self.scan_buf::<false, true>(buf, &mut |_, _| {
            count += 1;
            true
        });
        count
    }
    /// Scan `buf` sequentially with automatic `pos == 0` (rare/miss zero-overhead jump) to
    /// `pos > 0` (fused sparse/dense scan) switching, optionally tracking 1-based line numbers.
    ///
    /// When `with_line_numbers == true`:
    /// - Before the first hit (`pos == 0`), runs the zero-newline-cost `find_first` kernel. If
    ///   no line matches, returns immediately without counting any newlines.
    /// - Once the first hit is found (`pos > 0`), counts newlines up to that line once and
    ///   switches to the fused single-pass scan + in-register `\n` popcount loop (AVX-512BW)
    ///   or incremental gap counting, never re-scanning earlier gaps.
    pub fn for_each_matching_line_with_options<F: FnMut(LineMatch<'_>)>(
        &self,
        buf: &[u8],
        with_line_numbers: bool,
        mut on_match: F,
    ) {
        if buf.len() < self.min_width {
            return;
        }
        if !with_line_numbers {
            let base_ptr = buf.as_ptr() as usize;
            self.scan_buf::<false, false>(buf, &mut |line, match_offset| {
                let byte_offset = (line.as_ptr() as usize).saturating_sub(base_ptr);
                on_match(LineMatch {
                    line,
                    match_offset,
                    byte_offset,
                    line_number: None,
                });
                true
            });
            return;
        }
        self.for_each_matching_line_numbered_dyn(buf, &mut on_match);
    }
    #[inline(never)]
    fn for_each_matching_line_numbered_dyn(
        &self,
        buf: &[u8],
        on_match: &mut dyn FnMut(LineMatch<'_>),
    ) {
        // Phase 1 (`pos == 0`, `with_line_numbers == true`): minimum-cost first-hit jump with zero
        // newline counting. If 0 hits, returns immediately without touching `\n` counters.
        let Some(first_hit) = self.find_first(buf) else {
            return;
        };

        // `with_line_numbers == true`:
        let raw_start = memrchr_newline(&buf[..first_hit]).map_or(0, |r| r + 1);
        let line_end =
            first_hit + memchr_newline(&buf[first_hit..]).unwrap_or(buf.len() - first_hit);
        let (mut start, mut end) = (raw_start, line_end);
        if end > start && buf[end - 1] == b'\r' {
            end -= 1;
        }
        while start < end && matches!(buf[start], b' ' | b'\t') {
            start += 1;
        }
        let first_line_no = 1 + count_newlines_simd(&buf[..raw_start]);
        let (resume_pos, resume_line_no) = if first_hit >= start && first_hit < end {
            on_match(LineMatch {
                line: &buf[start..end],
                match_offset: first_hit - start,
                byte_offset: start,
                line_number: Some(first_line_no),
            });
            let next = line_end.saturating_add(1).min(buf.len());
            (next, first_line_no + usize::from(line_end < buf.len()))
        } else {
            // Pattern matched leading/trailing whitespace before line content; scan from line start.
            (raw_start, first_line_no)
        };
        if resume_pos >= buf.len() {
            return;
        }
        // Phase 2 (`pos > 0`): fused single-pass scan + newline popcount on suffix.
        let tail = &buf[resume_pos..];
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        if detect::avx512bw() && tail.len() >= 64 + self.max_shift {
            if let Some(sb) = self.shared_bigram
                && !sb.has_newline
                && tail.len() >= 65
            {
                unsafe {
                    match sb.count {
                        2 => self.scan_lines_numbered_shared_avx512::<2>(
                            tail,
                            sb,
                            resume_pos,
                            resume_line_no,
                            on_match,
                        ),
                        _ => self.scan_lines_numbered_shared_avx512::<3>(
                            tail,
                            sb,
                            resume_pos,
                            resume_line_no,
                            on_match,
                        ),
                    }
                }
                return;
            }
            if self.branches.len() == 1 && self.branches[0].singles.len() >= 2 {
                unsafe {
                    self.scan_lines_numbered_single_avx512(
                        tail,
                        resume_pos,
                        resume_line_no,
                        on_match,
                    );
                }
                return;
            }
        }
        // Portable / non-AVX-512BW fallback: incremental gap newline counting after first hit.
        let base_ptr = buf.as_ptr() as usize;
        let mut counted_to = resume_pos;
        let mut cur_line_no = resume_line_no;
        self.scan_buf::<false, false>(tail, &mut |line, match_offset| {
            let byte_offset = (line.as_ptr() as usize).saturating_sub(base_ptr);
            if byte_offset > counted_to {
                cur_line_no += count_newlines_simd(&buf[counted_to..byte_offset]);
                counted_to = byte_offset;
            }
            on_match(LineMatch {
                line,
                match_offset,
                byte_offset,
                line_number: Some(cur_line_no),
            });
            true
        });
    }
    /// Scan `buf` in parallel newline-aligned `256 KiB` chunks using [`crate::pool::global_pool`],
    /// preserving exact canonical file order and optionally providing exact 1-based line numbers.
    ///
    /// When `with_line_numbers == true` and no chunk matches, returns immediately with zero
    /// newline counting across the entire buffer.
    pub fn par_for_each_matching_line_with_options<
        T: Send,
        F: Fn(LineMatch<'_>) -> Option<T> + Sync,
    >(
        &self,
        buf: &[u8],
        with_line_numbers: bool,
        map: F,
    ) -> Vec<T> {
        self.par_for_each_matching_line_chunked(
            buf,
            DEFAULT_PAR_CHUNK_BYTES,
            with_line_numbers,
            map,
        )
    }
    /// Parallel newline-aligned scanner with configurable chunk size (`0` uses
    /// [`DEFAULT_PAR_CHUNK_BYTES`] = `256 KiB`), exact file order, and optional 1-based line numbers.
    pub fn par_for_each_matching_line_chunked<T: Send, F: Fn(LineMatch<'_>) -> Option<T> + Sync>(
        &self,
        buf: &[u8],
        chunk_bytes: usize,
        with_line_numbers: bool,
        map: F,
    ) -> Vec<T> {
        let unit = if chunk_bytes == 0 {
            DEFAULT_PAR_CHUNK_BYTES
        } else {
            chunk_bytes.max(64 * 1024)
        };
        if buf.len() < unit * 2 || crate::pool::effective_threads() <= 1 {
            let mut out = Vec::new();
            self.for_each_matching_line_with_options(buf, with_line_numbers, |m| {
                if let Some(v) = map(m) {
                    out.push(v);
                }
            });
            return out;
        }
        let ranges = Self::split_newline_chunks(buf, unit);
        let pool = crate::pool::global_pool();
        if !with_line_numbers {
            let chunk_vecs: Vec<Vec<T>> =
                pool.par_map_indexed(ranges.len(), 2, &|i, _: &mut ()| {
                    let r = ranges[i].clone();
                    let chunk = &buf[r.clone()];
                    let mut local = Vec::new();
                    self.for_each_matching_line_with_options(chunk, false, |mut m| {
                        m.byte_offset += r.start;
                        if let Some(v) = map(m) {
                            local.push(v);
                        }
                    });
                    local
                });
            let total: usize = chunk_vecs.iter().map(Vec::len).sum();
            let mut out = Vec::with_capacity(total);
            for v in chunk_vecs {
                out.extend(v);
            }
            return out;
        }
        // `with_line_numbers == true`:
        // Pass 1: find local hits per chunk (`pos == 0` skips newline counting on 0-hit chunks!).
        let chunk_hits: Vec<Vec<(usize, usize, usize, usize)>> =
            pool.par_map_indexed(ranges.len(), 2, &|i, _: &mut ()| {
                let chunk = &buf[ranges[i].clone()];
                let mut local = Vec::new();
                self.for_each_matching_line_with_options(chunk, true, |m| {
                    local.push((
                        m.byte_offset,
                        m.byte_offset + m.line.len(),
                        m.match_offset,
                        m.line_number.unwrap_or(1),
                    ));
                });
                local
            });
        let Some(last_hit_chunk) = chunk_hits.iter().rposition(|v| !v.is_empty()) else {
            return Vec::new();
        };
        // Compute line-number prefix sums only for chunks preceding `last_hit_chunk`.
        let mut base_lines = vec![0usize; last_hit_chunk + 1];
        if last_hit_chunk > 0 {
            let nl_counts: Vec<usize> =
                pool.par_map_indexed(last_hit_chunk, 2, &|i, _: &mut ()| {
                    count_newlines_simd(&buf[ranges[i].clone()])
                });
            let mut acc = 0usize;
            for (i, cnt) in nl_counts.into_iter().enumerate() {
                acc += cnt;
                base_lines[i + 1] = acc;
            }
        }
        // Pass 2: materialize mapped results in exact canonical file order.
        let active_chunks = last_hit_chunk + 1;
        let mapped_chunks: Vec<Vec<T>> =
            pool.par_map_indexed(active_chunks, 2, &|i, _: &mut ()| {
                let hits = &chunk_hits[i];
                if hits.is_empty() {
                    return Vec::new();
                }
                let r_start = ranges[i].start;
                let base_ln = base_lines[i];
                let mut local = Vec::with_capacity(hits.len());
                for &(rel_s, rel_e, match_offset, local_ln) in hits {
                    let m = LineMatch {
                        line: &buf[r_start + rel_s..r_start + rel_e],
                        match_offset,
                        byte_offset: r_start + rel_s,
                        line_number: Some(base_ln + local_ln),
                    };
                    if let Some(v) = map(m) {
                        local.push(v);
                    }
                }
                local
            });
        let total: usize = mapped_chunks.iter().map(Vec::len).sum();
        let mut out = Vec::with_capacity(total);
        for v in mapped_chunks {
            out.extend(v);
        }
        out
    }
    #[inline]
    fn split_newline_chunks(buf: &[u8], unit: usize) -> Vec<core::ops::Range<usize>> {
        let mut ranges = Vec::with_capacity((buf.len() / unit) + 1);
        let mut start = 0usize;
        while start < buf.len() {
            let mut end = (start + unit).min(buf.len());
            if end < buf.len() {
                if let Some(nl) = memchr_newline(&buf[end..]) {
                    end += nl + 1;
                } else {
                    end = buf.len();
                }
            }
            ranges.push(start..end);
            start = end;
        }
        ranges
    }
    /// Scan `buf` in parallel newline-aligned chunks, mapping each matching line in canonical order.
    ///
    /// Pass `min_unit_bytes == 0` to use the default `256 KiB` chunk size ([`DEFAULT_PAR_CHUNK_BYTES`]).
    pub fn par_for_each_matching_line<T: Send, F: Fn(&[u8], usize) -> Option<T> + Sync>(
        &self,
        buf: &[u8],
        min_unit_bytes: usize,
        map: F,
    ) -> Vec<T> {
        self.par_for_each_matching_line_chunked(buf, min_unit_bytes, false, |m| {
            map(m.line, m.match_offset)
        })
    }
    /// Count matching lines in parallel across newline-aligned chunks.
    ///
    /// Pass `min_unit_bytes == 0` to use the default `256 KiB` chunk size ([`DEFAULT_PAR_CHUNK_BYTES`]).
    pub fn par_count_decided_lines(&self, buf: &[u8], min_unit_bytes: usize) -> usize {
        let unit = if min_unit_bytes == 0 {
            DEFAULT_PAR_CHUNK_BYTES
        } else {
            min_unit_bytes.max(64 * 1024)
        };
        if buf.len() < unit * 2 || crate::pool::effective_threads() <= 1 {
            return self.count_decided_lines(buf);
        }
        let ranges = Self::split_newline_chunks(buf, unit);
        crate::pool::global_pool()
            .par_map_indexed(ranges.len(), 2, &|i, _: &mut ()| {
                self.count_decided_lines(&buf[ranges[i].clone()])
            })
            .into_iter()
            .sum()
    }
    #[inline(always)]
    fn dispatch_hit_with_end<const FAST_COUNT: bool>(
        buf: &[u8],
        hit: usize,
        known_line_end: Option<usize>,
        next_min_pos: &mut usize,
        on_hit: &mut dyn FnMut(&[u8], usize) -> bool,
    ) {
        if FAST_COUNT && !matches!(buf[hit], b' ' | b'\t' | b'\r' | b'\n') {
            if buf[hit] == b'"' && hit > 0 && buf[hit - 1] == b'\\' {
                let mut k = hit - 1;
                while k > 0 && buf[k - 1] == b'\\' {
                    k -= 1;
                }
                if ((hit - k) & 1) == 1 {
                    return;
                }
            }
            if on_hit(&[], hit) {
                let line_end = known_line_end.unwrap_or_else(|| {
                    hit + memchr_newline(&buf[hit..]).unwrap_or(buf.len() - hit)
                });
                *next_min_pos = line_end.saturating_add(1).min(buf.len());
            }
            return;
        }
        let raw_start = memrchr_newline(&buf[*next_min_pos..hit])
            .map_or(*next_min_pos, |r| *next_min_pos + r + 1);
        let line_end = known_line_end
            .unwrap_or_else(|| hit + memchr_newline(&buf[hit..]).unwrap_or(buf.len() - hit));
        let (mut start, mut end) = (raw_start, line_end);
        if end > start && buf[end - 1] == b'\r' {
            end -= 1;
        }
        while start < end && matches!(buf[start], b' ' | b'\t') {
            start += 1;
        }
        if hit >= start && hit < end && on_hit(&buf[start..end], hit - start) {
            *next_min_pos = line_end.saturating_add(1).min(buf.len());
        }
    }
    #[allow(dead_code)]
    #[inline(always)]
    fn handle_mask<const FIND_FIRST: bool, const FAST_COUNT: bool>(
        buf: &[u8],
        base_pos: usize,
        mut m: u64,
        next_min_pos: &mut usize,
        on_hit: &mut dyn FnMut(&[u8], usize) -> bool,
    ) -> Option<usize> {
        if m == 0 {
            return None;
        }
        if FIND_FIRST {
            return Some(base_pos + m.trailing_zeros() as usize);
        }
        while m != 0 {
            let hit = base_pos + m.trailing_zeros() as usize;
            if hit >= *next_min_pos {
                Self::dispatch_hit_with_end::<FAST_COUNT>(buf, hit, None, next_min_pos, on_hit);
            }
            m &= m.wrapping_sub(1);
        }
        None
    }
    #[allow(dead_code)]
    #[inline(always)]
    fn handle_mask_with_nl<const FIND_FIRST: bool, const FAST_COUNT: bool>(
        buf: &[u8],
        base_pos: usize,
        mut m: u64,
        nl_mask: u64,
        next_min_pos: &mut usize,
        on_hit: &mut dyn FnMut(&[u8], usize) -> bool,
    ) -> Option<usize> {
        if m == 0 {
            return None;
        }
        if FIND_FIRST {
            return Some(base_pos + m.trailing_zeros() as usize);
        }
        while m != 0 {
            let lane = m.trailing_zeros() as usize;
            let hit = base_pos + lane;
            if hit >= *next_min_pos {
                let tail_nl = nl_mask >> lane;
                let known_end = (tail_nl != 0).then(|| hit + tail_nl.trailing_zeros() as usize);
                Self::dispatch_hit_with_end::<FAST_COUNT>(
                    buf,
                    hit,
                    known_end,
                    next_min_pos,
                    on_hit,
                );
                if known_end.is_some() && *next_min_pos < base_pos + 64 {
                    let skip_lanes = *next_min_pos - base_pos;
                    m &= !((1u64 << skip_lanes).wrapping_sub(1));
                    continue;
                }
            }
            m &= m.wrapping_sub(1);
        }
        None
    }
    #[inline(never)]
    fn scan_buf<const FIND_FIRST: bool, const FAST_COUNT: bool>(
        &self,
        buf: &[u8],
        on_hit: &mut dyn FnMut(&[u8], usize) -> bool,
    ) -> Option<usize> {
        if buf.len() < self.min_width {
            return None;
        }
        let long = buf.len() >= 64 + self.max_shift;
        crate::dispatch_arch!(
            avx512(long) => unsafe { self.scan_blocks_avx512::<FIND_FIRST, FAST_COUNT>(buf, on_hit) },
            avx2(long) => unsafe { self.scan_blocks_avx2::<FIND_FIRST, FAST_COUNT>(buf, on_hit) },
            sse(long && detect::ssse3() && detect::sse4_1()) => unsafe { self.scan_blocks_64::<FIND_FIRST, FAST_COUNT>(buf, on_hit, |m, p| m.eval_block64_sse42(p)) },
            neon(long) => unsafe { self.scan_blocks_64::<FIND_FIRST, FAST_COUNT>(buf, on_hit, |m, p| m.eval_block64_neon(p)) },
            wasm(long) => unsafe { self.scan_blocks_64::<FIND_FIRST, FAST_COUNT>(buf, on_hit, |m, p| m.eval_block64_wasm(p)) },
            scalar => { let _ = long; self.scan_tail_scalar::<FIND_FIRST, FAST_COUNT>(buf, 0, 0, on_hit) },
        )
    }
    fn scan_tail_scalar<const FIND_FIRST: bool, const FAST_COUNT: bool>(
        &self,
        buf: &[u8],
        mut pos: usize,
        mut next_min_pos: usize,
        on_hit: &mut dyn FnMut(&[u8], usize) -> bool,
    ) -> Option<usize> {
        let end = buf.len().checked_sub(self.min_width).map(|v| v + 1)?;
        while pos < end {
            if self.eval_scalar_at(buf, pos) {
                if FIND_FIRST {
                    return Some(pos);
                }
                if pos >= next_min_pos {
                    Self::dispatch_hit_with_end::<FAST_COUNT>(
                        buf,
                        pos,
                        None,
                        &mut next_min_pos,
                        on_hit,
                    );
                    if next_min_pos > pos {
                        pos = next_min_pos;
                        continue;
                    }
                }
            }
            pos += 1;
        }
        None
    }
    #[cfg(any(
        all(
            any(target_arch = "x86_64", target_arch = "x86"),
            target_feature = "sse2"
        ),
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    ))]
    unsafe fn scan_blocks_64<const FIND_FIRST: bool, const FAST_COUNT: bool>(
        &self,
        buf: &[u8],
        on_hit: &mut dyn FnMut(&[u8], usize) -> bool,
        eval_block: impl Fn(&Self, *const u8) -> u64,
    ) -> Option<usize> {
        let (mut at, mut next_min_pos, limit) = (0usize, 0usize, buf.len() - self.max_shift);
        while at + 64 <= limit {
            let m = eval_block(self, unsafe { buf.as_ptr().add(at) });
            if let Some(hit) =
                Self::handle_mask::<FIND_FIRST, FAST_COUNT>(buf, at, m, &mut next_min_pos, on_hit)
            {
                return Some(hit);
            }
            at = (at + 64).max(next_min_pos);
        }
        self.scan_tail_scalar::<FIND_FIRST, FAST_COUNT>(buf, at, next_min_pos, on_hit)
    }
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn confirm_single_or_mask<const FIND_FIRST: bool, const FAST_COUNT: bool>(
        b: &MaskBranch,
        buf: &[u8],
        base: usize,
        m: u64,
        next_min_pos: &mut usize,
        on_hit: &mut dyn FnMut(&[u8], usize) -> bool,
        get_nl: impl FnOnce() -> u64,
        eval_rest: impl FnOnce(u64) -> u64,
    ) -> Option<usize> {
        if base + 64 <= *next_min_pos {
            return None;
        }
        if (m & m.wrapping_sub(1)) == 0 {
            let lane = m.trailing_zeros() as usize;
            let pos = base + lane;
            if pos >= *next_min_pos && b.eval_scalar_at(buf, pos) {
                if FIND_FIRST {
                    return Some(pos);
                }
                let tail_nl = get_nl() >> lane;
                let known_end = (tail_nl != 0).then(|| pos + tail_nl.trailing_zeros() as usize);
                Self::dispatch_hit_with_end::<FAST_COUNT>(
                    buf,
                    pos,
                    known_end,
                    next_min_pos,
                    on_hit,
                );
            }
            return None;
        }
        let rm = eval_rest(m);
        if rm == 0 {
            return None;
        }
        let nl_mask = if !FIND_FIRST { get_nl() } else { 0 };
        Self::handle_mask_with_nl::<FIND_FIRST, FAST_COUNT>(
            buf,
            base,
            rm,
            nl_mask,
            next_min_pos,
            on_hit,
        )
    }
    #[allow(dead_code)]
    #[inline(always)]
    fn refine_leftmost_on_line(
        &self,
        buf: &[u8],
        cand: usize,
        mut start: usize,
        max_off: usize,
        min_pos: usize,
    ) -> usize {
        if max_off == 0 || start <= min_pos {
            return start;
        }
        let mut lo = (cand + 1).saturating_sub(max_off).max(min_pos);
        // Never cross a newline boundary backwards from `start`.
        let mut scan = start;
        while scan > lo {
            scan -= 1;
            if buf[scan] == b'\n' {
                lo = scan + 1;
                break;
            }
        }
        for p in lo..start {
            if self.eval_scalar_at(buf, p) {
                start = p;
                break;
            }
        }
        start
    }
    #[allow(dead_code, clippy::too_many_arguments)]
    #[inline(always)]
    fn confirm_shared_bigram_mask<
        const N_ARMS: usize,
        const FIND_FIRST: bool,
        const FAST_COUNT: bool,
    >(
        &self,
        sb: SharedBigram23,
        buf: &[u8],
        base: usize,
        mut m: u64,
        best: &mut Option<usize>,
        next_min_pos: &mut usize,
        on_hit: &mut dyn FnMut(&[u8], usize) -> bool,
    ) -> Option<usize> {
        let ptr = buf.as_ptr();
        while m != 0 {
            let lane = m.trailing_zeros() as usize;
            let cand = base + lane;
            if FIND_FIRST {
                if let Some(b) = *best
                    && cand >= b.saturating_add(sb.max_off)
                {
                    return Some(b);
                }
                let b0 = unsafe { *ptr.add(cand) };
                let b1 = unsafe { *ptr.add(cand + 1) };
                for k in 0..N_ARMS {
                    let arm = sb.arms[k];
                    if b0 == arm.b0 && b1 == arm.b1 && cand >= arm.pair_off {
                        let start = cand - arm.pair_off;
                        if best.is_none_or(|b| start < b)
                            && self.branches[k].eval_scalar_at(buf, start)
                        {
                            *best = Some(start);
                        }
                    }
                }
                if let Some(b) = *best
                    && cand >= b.saturating_add(sb.max_off)
                {
                    return Some(b);
                }
                m &= m.wrapping_sub(1);
            } else {
                if cand >= *next_min_pos {
                    let b0 = unsafe { *ptr.add(cand) };
                    let b1 = unsafe { *ptr.add(cand + 1) };
                    let mut hit_start: Option<usize> = None;
                    for k in 0..N_ARMS {
                        let arm = sb.arms[k];
                        if b0 == arm.b0 && b1 == arm.b1 && cand >= arm.pair_off {
                            let start = cand - arm.pair_off;
                            if start >= *next_min_pos
                                && hit_start.is_none_or(|h| start < h)
                                && self.branches[k].eval_scalar_at(buf, start)
                            {
                                hit_start = Some(start);
                            }
                        }
                    }
                    if let Some(mut start) = hit_start {
                        if !FAST_COUNT && sb.max_off > 0 {
                            start = self.refine_leftmost_on_line(
                                buf,
                                cand,
                                start,
                                sb.max_off,
                                *next_min_pos,
                            );
                        }
                        Self::dispatch_hit_with_end::<FAST_COUNT>(
                            buf,
                            start,
                            None,
                            next_min_pos,
                            on_hit,
                        );
                        if *next_min_pos >= base + 64 {
                            return None;
                        }
                        if *next_min_pos > base {
                            let skip_lanes = *next_min_pos - base;
                            m &= !((1u64 << skip_lanes).wrapping_sub(1));
                            continue;
                        }
                    }
                }
                m &= m.wrapping_sub(1);
            }
        }
        None
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    #[target_feature(enable = "avx512f,avx512bw")]
    unsafe fn scan_shared_bigram_avx512<
        const N_ARMS: usize,
        const FIND_FIRST: bool,
        const FAST_COUNT: bool,
    >(
        &self,
        sb: SharedBigram23,
        buf: &[u8],
        on_hit: &mut dyn FnMut(&[u8], usize) -> bool,
    ) -> Option<usize> {
        use crate::x86_arch::*;
        let scan_limit = buf.len() - 1;
        let mut at = 0usize;
        let mut next_min_pos = 0usize;
        let mut best: Option<usize> = None;
        unsafe {
            let (k0_0, k0_1) = (
                _mm512_set1_epi8(sb.arms[0].b0 as i8),
                _mm512_set1_epi8(sb.arms[0].b1 as i8),
            );
            let (k1_0, k1_1) = (
                _mm512_set1_epi8(sb.arms[1].b0 as i8),
                _mm512_set1_epi8(sb.arms[1].b1 as i8),
            );
            let (k2_0, k2_1) = if N_ARMS == 3 {
                (
                    _mm512_set1_epi8(sb.arms[2].b0 as i8),
                    _mm512_set1_epi8(sb.arms[2].b1 as i8),
                )
            } else {
                (_mm512_setzero_si512(), _mm512_setzero_si512())
            };
            let eval64 = |p: *const u8| -> u64 {
                let v0 = _mm512_loadu_si512(p as _);
                let v1 = _mm512_loadu_si512(p.add(1) as _);
                let mut m = (_mm512_cmpeq_epi8_mask(v0, k0_0) & _mm512_cmpeq_epi8_mask(v1, k0_1))
                    | (_mm512_cmpeq_epi8_mask(v0, k1_0) & _mm512_cmpeq_epi8_mask(v1, k1_1));
                if N_ARMS == 3 {
                    m |= _mm512_cmpeq_epi8_mask(v0, k2_0) & _mm512_cmpeq_epi8_mask(v1, k2_1);
                }
                m
            };
            // 2x unrolled (128 B/iter), sharing only 2 loads per 64 B across all 2..=3 arms.
            while at + 128 <= scan_limit {
                let p = buf.as_ptr().add(at);
                let ma = eval64(p);
                let mb = eval64(p.add(64));
                if (ma | mb) == 0 {
                    at += 128;
                    if FIND_FIRST
                        && let Some(b) = best
                        && at >= b.saturating_add(sb.max_off)
                    {
                        return Some(b);
                    }
                    continue;
                }
                if ma != 0
                    && let Some(h) = self
                        .confirm_shared_bigram_mask::<N_ARMS, FIND_FIRST, FAST_COUNT>(
                            sb,
                            buf,
                            at,
                            ma,
                            &mut best,
                            &mut next_min_pos,
                            on_hit,
                        )
                {
                    return Some(h);
                }
                if FIND_FIRST
                    && let Some(b) = best
                    && at + 64 >= b.saturating_add(sb.max_off)
                {
                    return Some(b);
                }
                if mb != 0
                    && (FIND_FIRST || at + 128 > next_min_pos)
                    && let Some(h) = self
                        .confirm_shared_bigram_mask::<N_ARMS, FIND_FIRST, FAST_COUNT>(
                            sb,
                            buf,
                            at + 64,
                            mb,
                            &mut best,
                            &mut next_min_pos,
                            on_hit,
                        )
                {
                    return Some(h);
                }
                at = if FIND_FIRST {
                    at + 128
                } else {
                    (at + 128).max(next_min_pos)
                };
                if FIND_FIRST
                    && let Some(b) = best
                    && at >= b.saturating_add(sb.max_off)
                {
                    return Some(b);
                }
            }
            while at + 64 <= scan_limit {
                let p = buf.as_ptr().add(at);
                let m = eval64(p);
                if m != 0
                    && let Some(h) = self
                        .confirm_shared_bigram_mask::<N_ARMS, FIND_FIRST, FAST_COUNT>(
                            sb,
                            buf,
                            at,
                            m,
                            &mut best,
                            &mut next_min_pos,
                            on_hit,
                        )
                {
                    return Some(h);
                }
                at = if FIND_FIRST {
                    at + 64
                } else {
                    (at + 64).max(next_min_pos)
                };
                if FIND_FIRST
                    && let Some(b) = best
                    && at >= b.saturating_add(sb.max_off)
                {
                    return Some(b);
                }
            }
        }
        if FIND_FIRST {
            if let Some(b) = best
                && at >= b.saturating_add(sb.max_off)
            {
                return Some(b);
            }
            let tail_start = at.saturating_sub(sb.max_off);
            let max_end = buf.len().checked_sub(self.min_width).map_or(0, |v| v + 1);
            let end = best.map_or(max_end, |b| b.min(max_end));
            for pos in tail_start..end {
                if self.eval_scalar_at(buf, pos) {
                    return Some(pos);
                }
            }
            return best;
        }
        let tail_pos = at.saturating_sub(sb.max_off).max(next_min_pos);
        self.scan_tail_scalar::<false, FAST_COUNT>(buf, tail_pos, next_min_pos, on_hit)
    }
    crate::x86_sse2! {
    #[target_feature(enable = "avx2")]
    unsafe fn scan_shared_bigram_avx2<
        const N_ARMS: usize,
        const FIND_FIRST: bool,
        const FAST_COUNT: bool,
    >(
        &self,
        sb: SharedBigram23,
        buf: &[u8],
        on_hit: &mut dyn FnMut(&[u8], usize) -> bool,
    ) -> Option<usize> {
        use crate::x86_arch::*;
        let scan_limit = buf.len() - 1;
        let mut at = 0usize;
        let mut next_min_pos = 0usize;
        let mut best: Option<usize> = None;
        unsafe {
            let (k0_0, k0_1) = (
                _mm256_set1_epi8(sb.arms[0].b0 as i8),
                _mm256_set1_epi8(sb.arms[0].b1 as i8),
            );
            let (k1_0, k1_1) = (
                _mm256_set1_epi8(sb.arms[1].b0 as i8),
                _mm256_set1_epi8(sb.arms[1].b1 as i8),
            );
            let (k2_0, k2_1) = if N_ARMS == 3 {
                (
                    _mm256_set1_epi8(sb.arms[2].b0 as i8),
                    _mm256_set1_epi8(sb.arms[2].b1 as i8),
                )
            } else {
                (_mm256_setzero_si256(), _mm256_setzero_si256())
            };
            let eval32 = |p: *const u8| -> Avx2M256i {
                let v0 = _mm256_loadu_si256(p as _);
                let v1 = _mm256_loadu_si256(p.add(1) as _);
                let mut o = _mm256_or_si256(
                    _mm256_and_si256(_mm256_cmpeq_epi8(v0, k0_0), _mm256_cmpeq_epi8(v1, k0_1)),
                    _mm256_and_si256(_mm256_cmpeq_epi8(v0, k1_0), _mm256_cmpeq_epi8(v1, k1_1)),
                );
                if N_ARMS == 3 {
                    o = _mm256_or_si256(
                        o,
                        _mm256_and_si256(_mm256_cmpeq_epi8(v0, k2_0), _mm256_cmpeq_epi8(v1, k2_1)),
                    );
                }
                o
            };
            while at + 64 <= scan_limit {
                let p = buf.as_ptr().add(at);
                let lo = eval32(p);
                let hi = eval32(p.add(32));
                let comb = _mm256_or_si256(lo, hi);
                if _mm256_testz_si256(comb, comb) == 1 {
                    at += 64;
                    if FIND_FIRST
                        && let Some(b) = best
                        && at >= b.saturating_add(sb.max_off)
                    {
                        return Some(b);
                    }
                    continue;
                }
                let m = (_mm256_movemask_epi8(lo) as u32 as u64)
                    | ((_mm256_movemask_epi8(hi) as u32 as u64) << 32);
                if let Some(h) = self.confirm_shared_bigram_mask::<N_ARMS, FIND_FIRST, FAST_COUNT>(
                    sb,
                    buf,
                    at,
                    m,
                    &mut best,
                    &mut next_min_pos,
                    on_hit,
                ) {
                    return Some(h);
                }
                at = if FIND_FIRST {
                    at + 64
                } else {
                    (at + 64).max(next_min_pos)
                };
                if FIND_FIRST
                    && let Some(b) = best
                    && at >= b.saturating_add(sb.max_off)
                {
                    return Some(b);
                }
            }
        }
        if FIND_FIRST {
            if let Some(b) = best
                && at >= b.saturating_add(sb.max_off)
            {
                return Some(b);
            }
            let tail_start = at.saturating_sub(sb.max_off);
            let max_end = buf.len().checked_sub(self.min_width).map_or(0, |v| v + 1);
            let end = best.map_or(max_end, |b| b.min(max_end));
            for pos in tail_start..end {
                if self.eval_scalar_at(buf, pos) {
                    return Some(pos);
                }
            }
            return best;
        }
        let tail_pos = at.saturating_sub(sb.max_off).max(next_min_pos);
        self.scan_tail_scalar::<false, FAST_COUNT>(buf, tail_pos, next_min_pos, on_hit)
    }
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    fn scan_tail_numbered_scalar(
        &self,
        slice: &[u8],
        mut pos: usize,
        mut next_min_pos: usize,
        mut line_at_pos: usize,
        base_byte_offset: usize,
        on_match: &mut dyn FnMut(LineMatch<'_>),
    ) {
        let Some(end_limit) = slice.len().checked_sub(self.min_width).map(|v| v + 1) else {
            return;
        };
        while pos < end_limit {
            if pos >= next_min_pos && self.eval_scalar_at(slice, pos) {
                let raw_start = memrchr_newline(&slice[next_min_pos..pos])
                    .map_or(next_min_pos, |r| next_min_pos + r + 1);
                let line_end = pos + memchr_newline(&slice[pos..]).unwrap_or(slice.len() - pos);
                let (mut start, mut end) = (raw_start, line_end);
                if end > start && slice[end - 1] == b'\r' {
                    end -= 1;
                }
                while start < end && matches!(slice[start], b' ' | b'\t') {
                    start += 1;
                }
                if pos >= start && pos < end {
                    on_match(LineMatch {
                        line: &slice[start..end],
                        match_offset: pos - start,
                        byte_offset: base_byte_offset + start,
                        line_number: Some(line_at_pos),
                    });
                    next_min_pos = line_end.saturating_add(1).min(slice.len());
                    line_at_pos += usize::from(line_end < slice.len());
                    pos = next_min_pos;
                    continue;
                }
            }
            if slice[pos] == b'\n' {
                line_at_pos += 1;
            }
            pos += 1;
        }
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    #[target_feature(enable = "avx512f,avx512bw,popcnt")]
    unsafe fn scan_lines_numbered_single_avx512(
        &self,
        slice: &[u8],
        base_byte_offset: usize,
        start_line_no: usize,
        on_match: &mut dyn FnMut(LineMatch<'_>),
    ) {
        use crate::x86_arch::*;
        let b = &self.branches[0];
        let limit = slice.len() - self.max_shift;
        let mut at = 0usize;
        let mut next_min_pos = 0usize;
        let mut line_at_cursor = start_line_no;
        unsafe {
            let (s0, k0, s1, k1, knl) = (
                b.singles[0].0 as usize,
                _mm512_set1_epi8(b.singles[0].1 as i8),
                b.singles[1].0 as usize,
                _mm512_set1_epi8(b.singles[1].1 as i8),
                _mm512_set1_epi8(b'\n' as i8),
            );
            let hit_nl = |p: *const u8| -> (u64, u64) {
                let v0 = _mm512_loadu_si512(p.add(s0) as _);
                let v1 = _mm512_loadu_si512(p.add(s1) as _);
                let m0 = _mm512_cmpeq_epi8_mask(v0, k0);
                let m = _mm512_mask_cmpeq_epi8_mask(m0, v1, k1);
                let nl = if s0 == 0 {
                    _mm512_cmpeq_epi8_mask(v0, knl)
                } else if s1 == 0 {
                    _mm512_cmpeq_epi8_mask(v1, knl)
                } else {
                    _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(p as _), knl)
                };
                (m, nl)
            };
            macro_rules! process_block {
                ($blk_at:expr, $p:expr, $m:expr, $nl:expr, $jumped:expr) => {{
                    if $blk_at + 64 <= next_min_pos {
                        // Already skipped by a previous long matching line.
                    } else if $m == 0 {
                        line_at_cursor += $nl.count_ones() as usize;
                    } else {
                        let mut rm = if ($m & $m.wrapping_sub(1)) == 0 {
                            let lane = $m.trailing_zeros() as usize;
                            if b.eval_scalar_at(slice, $blk_at + lane) {
                                $m
                            } else {
                                0
                            }
                        } else {
                            Self::eval_branch_rest_avx512(b, $p, $m, 2)
                        };
                        if rm == 0 {
                            line_at_cursor += $nl.count_ones() as usize;
                        } else {
                            let mut blk_jumped: Option<usize> = None;
                            while rm != 0 {
                                let lane = rm.trailing_zeros() as usize;
                                let hit = $blk_at + lane;
                                if hit >= next_min_pos {
                                    let hit_line_no = line_at_cursor
                                        + ($nl & ((1u64 << lane) - 1)).count_ones() as usize;
                                    let raw_start = memrchr_newline(&slice[next_min_pos..hit])
                                        .map_or(next_min_pos, |r| next_min_pos + r + 1);
                                    let tail_nl = $nl >> lane;
                                    let line_end = if tail_nl != 0 {
                                        hit + tail_nl.trailing_zeros() as usize
                                    } else {
                                        hit + memchr_newline(&slice[hit..])
                                            .unwrap_or(slice.len() - hit)
                                    };
                                    let (mut start, mut end) = (raw_start, line_end);
                                    if end > start && slice[end - 1] == b'\r' {
                                        end -= 1;
                                    }
                                    while start < end && matches!(slice[start], b' ' | b'\t') {
                                        start += 1;
                                    }
                                    if hit >= start && hit < end {
                                        on_match(LineMatch {
                                            line: &slice[start..end],
                                            match_offset: hit - start,
                                            byte_offset: base_byte_offset + start,
                                            line_number: Some(hit_line_no),
                                        });
                                        next_min_pos = line_end.saturating_add(1).min(slice.len());
                                        if next_min_pos >= $blk_at + 64 {
                                            blk_jumped = Some(
                                                hit_line_no + usize::from(line_end < slice.len()),
                                            );
                                            break;
                                        }
                                        let skip_lanes = next_min_pos - $blk_at;
                                        rm &= !((1u64 << skip_lanes).wrapping_sub(1));
                                        continue;
                                    }
                                }
                                rm &= rm.wrapping_sub(1);
                            }
                            if let Some(next_ln) = blk_jumped {
                                line_at_cursor = next_ln;
                                $jumped = true;
                            } else {
                                line_at_cursor += $nl.count_ones() as usize;
                            }
                        }
                    }
                }};
            }
            // 4x unrolled (256 B/iter) fused match + in-register `\n` popcount.
            while at + 256 <= limit {
                let p = slice.as_ptr().add(at);
                let (m0, nl0) = hit_nl(p);
                let (m1, nl1) = hit_nl(p.add(64));
                let (m2, nl2) = hit_nl(p.add(128));
                let (m3, nl3) = hit_nl(p.add(192));
                if (m0 | m1 | m2 | m3) == 0 {
                    line_at_cursor +=
                        (nl0.count_ones() + nl1.count_ones() + nl2.count_ones() + nl3.count_ones())
                            as usize;
                    at += 256;
                    continue;
                }
                let mut jumped = false;
                process_block!(at, p, m0, nl0, jumped);
                if jumped {
                    at = next_min_pos;
                    continue;
                }
                process_block!(at + 64, p.add(64), m1, nl1, jumped);
                if jumped {
                    at = next_min_pos;
                    continue;
                }
                process_block!(at + 128, p.add(128), m2, nl2, jumped);
                if jumped {
                    at = next_min_pos;
                    continue;
                }
                process_block!(at + 192, p.add(192), m3, nl3, jumped);
                at = if jumped { next_min_pos } else { at + 256 };
            }
            while at + 64 <= limit {
                let p = slice.as_ptr().add(at);
                let (m, nl_mask) = hit_nl(p);
                let mut jumped = false;
                process_block!(at, p, m, nl_mask, jumped);
                at = if jumped { next_min_pos } else { at + 64 };
            }
        }
        self.scan_tail_numbered_scalar(
            slice,
            at,
            next_min_pos,
            line_at_cursor,
            base_byte_offset,
            on_match,
        );
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    #[target_feature(enable = "avx512f,avx512bw,popcnt")]
    unsafe fn scan_lines_numbered_shared_avx512<const N_ARMS: usize>(
        &self,
        slice: &[u8],
        sb: SharedBigram23,
        base_byte_offset: usize,
        start_line_no: usize,
        on_match: &mut dyn FnMut(LineMatch<'_>),
    ) {
        use crate::x86_arch::*;
        let scan_limit = slice.len() - 1;
        let mut at = 0usize;
        let mut next_min_pos = 0usize;
        let mut line_at_cursor = start_line_no;
        unsafe {
            let (k0_0, k0_1) = (
                _mm512_set1_epi8(sb.arms[0].b0 as i8),
                _mm512_set1_epi8(sb.arms[0].b1 as i8),
            );
            let (k1_0, k1_1) = (
                _mm512_set1_epi8(sb.arms[1].b0 as i8),
                _mm512_set1_epi8(sb.arms[1].b1 as i8),
            );
            let (k2_0, k2_1) = if N_ARMS == 3 {
                (
                    _mm512_set1_epi8(sb.arms[2].b0 as i8),
                    _mm512_set1_epi8(sb.arms[2].b1 as i8),
                )
            } else {
                (_mm512_setzero_si512(), _mm512_setzero_si512())
            };
            let knl = _mm512_set1_epi8(b'\n' as i8);
            let ptr = slice.as_ptr();
            while at + 64 <= scan_limit {
                let p = ptr.add(at);
                let v0 = _mm512_loadu_si512(p as _);
                let v1 = _mm512_loadu_si512(p.add(1) as _);
                let mut m = (_mm512_cmpeq_epi8_mask(v0, k0_0) & _mm512_cmpeq_epi8_mask(v1, k0_1))
                    | (_mm512_cmpeq_epi8_mask(v0, k1_0) & _mm512_cmpeq_epi8_mask(v1, k1_1));
                if N_ARMS == 3 {
                    m |= _mm512_cmpeq_epi8_mask(v0, k2_0) & _mm512_cmpeq_epi8_mask(v1, k2_1);
                }
                // Reuse already-loaded `v0` register for zero-load newline popcount!
                let nl_mask = _mm512_cmpeq_epi8_mask(v0, knl);
                if m == 0 {
                    line_at_cursor += nl_mask.count_ones() as usize;
                    at += 64;
                    continue;
                }
                let mut jumped: Option<usize> = None;
                while m != 0 {
                    let lane = m.trailing_zeros() as usize;
                    let cand = at + lane;
                    if cand >= next_min_pos {
                        let b0 = *ptr.add(cand);
                        let b1 = *ptr.add(cand + 1);
                        let mut hit_start: Option<usize> = None;
                        for k in 0..N_ARMS {
                            let arm = sb.arms[k];
                            if b0 == arm.b0 && b1 == arm.b1 && cand >= arm.pair_off {
                                let start = cand - arm.pair_off;
                                if start >= next_min_pos
                                    && hit_start.is_none_or(|h| start < h)
                                    && self.branches[k].eval_scalar_at(slice, start)
                                {
                                    hit_start = Some(start);
                                }
                            }
                        }
                        if let Some(mut hit) = hit_start {
                            if sb.max_off > 0 {
                                hit = self.refine_leftmost_on_line(
                                    slice,
                                    cand,
                                    hit,
                                    sb.max_off,
                                    next_min_pos,
                                );
                            }
                            let hit_line_no = line_at_cursor
                                + (nl_mask & ((1u64 << lane) - 1)).count_ones() as usize;
                            let raw_start = memrchr_newline(&slice[next_min_pos..hit])
                                .map_or(next_min_pos, |r| next_min_pos + r + 1);
                            let tail_nl = nl_mask >> lane;
                            let line_end = if tail_nl != 0 {
                                cand + tail_nl.trailing_zeros() as usize
                            } else {
                                cand + memchr_newline(&slice[cand..]).unwrap_or(slice.len() - cand)
                            };
                            let (mut start, mut end) = (raw_start, line_end);
                            if end > start && slice[end - 1] == b'\r' {
                                end -= 1;
                            }
                            while start < end && matches!(slice[start], b' ' | b'\t') {
                                start += 1;
                            }
                            if hit >= start && hit < end {
                                on_match(LineMatch {
                                    line: &slice[start..end],
                                    match_offset: hit - start,
                                    byte_offset: base_byte_offset + start,
                                    line_number: Some(hit_line_no),
                                });
                                next_min_pos = line_end.saturating_add(1).min(slice.len());
                                if next_min_pos >= at + 64 {
                                    jumped =
                                        Some(hit_line_no + usize::from(line_end < slice.len()));
                                    break;
                                }
                                let skip_lanes = next_min_pos - at;
                                m &= !((1u64 << skip_lanes).wrapping_sub(1));
                                continue;
                            }
                        }
                    }
                    m &= m.wrapping_sub(1);
                }
                if let Some(next_ln) = jumped {
                    at = next_min_pos;
                    line_at_cursor = next_ln;
                } else {
                    line_at_cursor += nl_mask.count_ones() as usize;
                    at += 64;
                }
            }
        }
        let tail_pos = at.saturating_sub(sb.max_off).max(next_min_pos);
        let tail_line_no = if tail_pos < at {
            line_at_cursor - count_newlines_simd(&slice[tail_pos..at])
        } else {
            line_at_cursor
        };
        self.scan_tail_numbered_scalar(
            slice,
            tail_pos,
            next_min_pos,
            tail_line_no,
            base_byte_offset,
            on_match,
        );
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    #[target_feature(enable = "avx512f,avx512bw")]
    unsafe fn scan_blocks_avx512<const FIND_FIRST: bool, const FAST_COUNT: bool>(
        &self,
        buf: &[u8],
        on_hit: &mut dyn FnMut(&[u8], usize) -> bool,
    ) -> Option<usize> {
        use crate::x86_arch::*;
        if let Some(sb) = self.shared_bigram
            && buf.len() >= 65
            && (FIND_FIRST || !sb.has_newline)
        {
            return unsafe {
                match sb.count {
                    2 => {
                        self.scan_shared_bigram_avx512::<2, FIND_FIRST, FAST_COUNT>(sb, buf, on_hit)
                    }
                    _ => {
                        self.scan_shared_bigram_avx512::<3, FIND_FIRST, FAST_COUNT>(sb, buf, on_hit)
                    }
                }
            };
        }
        let (mut at, mut next_min_pos, limit) = (0usize, 0usize, buf.len() - self.max_shift);
        unsafe {
            if self.branches.len() == 1 && self.branches[0].singles.len() >= 2 {
                let b = &self.branches[0];
                let (s0, k0, s1, k1, knl) = (
                    b.singles[0].0 as usize,
                    _mm512_set1_epi8(b.singles[0].1 as i8),
                    b.singles[1].0 as usize,
                    _mm512_set1_epi8(b.singles[1].1 as i8),
                    _mm512_set1_epi8(b'\n' as i8),
                );
                let hit2 = |p: *const u8| {
                    let m0 = _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(p.add(s0) as _), k0);
                    _mm512_mask_cmpeq_epi8_mask(m0, _mm512_loadu_si512(p.add(s1) as _), k1)
                };
                macro_rules! step_hit {
                    ($base:expr, $acc:expr, $p:expr) => {
                        if $acc != 0 {
                            let _ = FAST_COUNT;
                            if let Some(h) = Self::confirm_single_or_mask::<FIND_FIRST, FAST_COUNT>(
                                b,
                                buf,
                                $base,
                                $acc,
                                &mut next_min_pos,
                                on_hit,
                                || _mm512_cmpeq_epi8_mask(_mm512_loadu_si512($p as _), knl),
                                |m| Self::eval_branch_rest_avx512(b, $p, m, 2),
                            ) {
                                return Some(h);
                            }
                        }
                    };
                }
                while at + 256 <= limit {
                    let p = buf.as_ptr().add(at);
                    let (m0, m1, m2, m3) =
                        (hit2(p), hit2(p.add(64)), hit2(p.add(128)), hit2(p.add(192)));
                    if (m0 | m1 | m2 | m3) == 0 {
                        at += 256;
                        continue;
                    }
                    step_hit!(at, m0, p);
                    step_hit!(at + 64, m1, p.add(64));
                    step_hit!(at + 128, m2, p.add(128));
                    step_hit!(at + 192, m3, p.add(192));
                    at = (at + 256).max(next_min_pos);
                }
                while at + 64 <= limit {
                    let p = buf.as_ptr().add(at);
                    let m = hit2(p);
                    step_hit!(at, m, p);
                    at = (at + 64).max(next_min_pos);
                }
                if FIND_FIRST && at < limit && limit >= 64 {
                    let tail_at = limit - 64;
                    let p = buf.as_ptr().add(tail_at);
                    let m = hit2(p);
                    step_hit!(tail_at, m, p);
                    return None;
                }
            } else if (2..=8).contains(&self.branches.len())
                && self.branches.iter().all(|b| b.singles.len() >= 2)
            {
                at = hoist_branch_2_to_8!(
                    self,
                    buf,
                    on_hit,
                    limit,
                    next_min_pos,
                    _mm512_setzero_si512(),
                    _mm512_set1_epi8,
                    |p: *const u8, b, s0, k0, s1, k1| {
                        let m0 = _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(p.add(s0) as _), k0);
                        let acc = if m0 == 0 {
                            0
                        } else {
                            _mm512_mask_cmpeq_epi8_mask(m0, _mm512_loadu_si512(p.add(s1) as _), k1)
                        };
                        if acc != 0 {
                            Self::eval_branch_rest_avx512(b, p, acc, 2)
                        } else {
                            0
                        }
                    }
                );
            } else {
                return self.scan_blocks_64::<FIND_FIRST, FAST_COUNT>(buf, on_hit, |m, p| {
                    m.eval_block64_avx512(p)
                });
            }
        }
        self.scan_tail_scalar::<FIND_FIRST, FAST_COUNT>(buf, at, next_min_pos, on_hit)
    }
    crate::x86_sse2! {
    #[target_feature(enable = "avx2")]
    unsafe fn scan_blocks_avx2<const FIND_FIRST: bool, const FAST_COUNT: bool>(&self, buf: &[u8], on_hit: &mut dyn FnMut(&[u8], usize) -> bool) -> Option<usize> {
        use crate::x86_arch::*;
        if let Some(sb) = self.shared_bigram
            && buf.len() >= 65
            && (FIND_FIRST || !sb.has_newline)
        {
            return unsafe {
                match sb.count {
                    2 => self.scan_shared_bigram_avx2::<2, FIND_FIRST, FAST_COUNT>(sb, buf, on_hit),
                    _ => self.scan_shared_bigram_avx2::<3, FIND_FIRST, FAST_COUNT>(sb, buf, on_hit),
                }
            };
        }
        let (mut at, mut next_min_pos, limit) = (0usize, 0usize, buf.len() - self.max_shift);
        unsafe {
            let pair32 = |p: *const u8, s0: usize, k0, s1: usize, k1| _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_loadu_si256(p.add(s0) as _), k0), _mm256_cmpeq_epi8(_mm256_loadu_si256(p.add(s1) as _), k1));
            if self.branches.len() == 1 && self.branches[0].singles.len() >= 2 {
                let b = &self.branches[0];
                let (s0, k0, s1, k1, knl) = (b.singles[0].0 as usize, _mm256_set1_epi8(b.singles[0].1 as i8), b.singles[1].0 as usize, _mm256_set1_epi8(b.singles[1].1 as i8), _mm256_set1_epi8(b'\n' as i8));
                macro_rules! step_hit2 {
                    ($off:expr, $lo:expr, $hi:expr, $p:expr) => {{
                        let o2 = _mm256_or_si256($lo, $hi);
                        if _mm256_testz_si256(o2, o2) == 0 && at + $off + 64 > next_min_pos {
                            let m = (_mm256_movemask_epi8($lo) as u32 as u64) | ((_mm256_movemask_epi8($hi) as u32 as u64) << 32);
                            if let Some(h) = Self::confirm_single_or_mask::<FIND_FIRST, FAST_COUNT>(
                                b, buf, at + $off, m, &mut next_min_pos, on_hit,
                                || {
                                    let nl_lo = _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_loadu_si256($p.add($off) as _), knl)) as u32 as u64;
                                    let nl_hi = _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_loadu_si256($p.add($off + 32) as _), knl)) as u32 as u64;
                                    nl_lo | (nl_hi << 32)
                                },
                                |_| Self::eval_branch_rest_avx2(b, $p.add($off), $lo, $hi, 2),
                            ) { return Some(h); }
                        }
                    }};
                }
                while at + 128 <= limit {
                    let p = buf.as_ptr().add(at);
                    let (a0, a1, a2, a3) = (pair32(p, s0, k0, s1, k1), pair32(p.add(32), s0, k0, s1, k1), pair32(p.add(64), s0, k0, s1, k1), pair32(p.add(96), s0, k0, s1, k1));
                    let o = _mm256_or_si256(_mm256_or_si256(a0, a1), _mm256_or_si256(a2, a3));
                    if _mm256_testz_si256(o, o) == 1 { at += 128; continue; }
                    step_hit2!(0, a0, a1, p);
                    step_hit2!(64, a2, a3, p);
                    at = (at + 128).max(next_min_pos);
                }
                while at + 64 <= limit {
                    let p = buf.as_ptr().add(at);
                    let (alo, ahi) = (pair32(p, s0, k0, s1, k1), pair32(p.add(32), s0, k0, s1, k1));
                    step_hit2!(0, alo, ahi, p);
                    at = (at + 64).max(next_min_pos);
                }
            } else if (2..=8).contains(&self.branches.len()) && self.branches.iter().all(|b| b.singles.len() >= 2) {
                at = hoist_branch_2_to_8!(self, buf, on_hit, limit, next_min_pos, _mm256_setzero_si256(), _mm256_set1_epi8, |p: *const u8, b, s0, k0, s1, k1| {
                    let (alo, ahi) = (pair32(p, s0, k0, s1, k1), pair32(p.add(32), s0, k0, s1, k1));
                    let o = _mm256_or_si256(alo, ahi);
                    if _mm256_testz_si256(o, o) == 0 { Self::eval_branch_rest_avx2(b, p, alo, ahi, 2) } else { 0 }
                });
            } else {
                return self.scan_blocks_64::<FIND_FIRST, FAST_COUNT>(buf, on_hit, |m, p| m.eval_block64_avx2(p));
            }
        }
        self.scan_tail_scalar::<FIND_FIRST, FAST_COUNT>(buf, at, next_min_pos, on_hit)
    }
    }
}
impl AndMask {
    pub fn from_masks(mut masks: Vec<JsonMask>) -> Option<Self> {
        if masks.is_empty() {
            return None;
        }
        // Smith's rule ordering: evaluate fewest-branch, most-selective literal masks first.
        masks.sort_by_key(|m| {
            let min_rank = m
                .branches
                .iter()
                .map(|b| {
                    b.singles
                        .first()
                        .map_or(255u8, |&(_, byte)| JSON_PREFILTER_RANK[byte as usize])
                })
                .max()
                .unwrap_or(255);
            (m.branches.len(), min_rank, m.max_shift)
        });
        Some(Self { masks })
    }
    pub fn masks(&self) -> &[JsonMask] {
        &self.masks
    }
    pub fn decides(&self) -> bool {
        self.masks.iter().all(JsonMask::decides)
    }
    pub fn matches_line(&self, line: &[u8]) -> bool {
        self.masks.iter().all(|m| m.matches(line))
    }
    /// Sound document-level Tesla rejection safe to run before JSONC stripping or Stage-1 parsing.
    ///
    /// Returns `true` if **any** eligible conjunctive mask fails to match anywhere in `data` and
    /// `data` contains no backslash (`\`, which could encode `\uXXXX` escapes).
    pub fn can_reject_document_before_strip(&self, data: &[u8]) -> bool {
        for m in &self.masks {
            if m.is_doc_prefilter_eligible() {
                match m.probe_doc_reject(data, b'\\') {
                    DocProbeOutcome::Rejectable => return true,
                    DocProbeOutcome::HasGuardByte => return false,
                    DocProbeOutcome::Matched => {}
                }
            }
        }
        false
    }
    pub fn to_conj_sigs512(&self) -> Option<Vec<JsonSig512>> {
        let mut out = Vec::with_capacity(self.masks.len());
        for m in &self.masks {
            let mut sigs = m.to_query_sigs512()?;
            if sigs.len() == 1 {
                out.push(sigs.pop().unwrap());
            } else {
                // Multi-branch mask: cannot narrow to a single 4-gram conjunct unless intersecting bits.
                let mut common = sigs[0].into_words();
                for s in &sigs[1..] {
                    let sw = s.into_words();
                    for k in 0..8 {
                        common[k] &= sw[k];
                    }
                }
                let cs = JsonSig512::from_words(common);
                if !cs.is_zero() {
                    out.push(cs);
                }
            }
        }
        (!out.is_empty()).then_some(out)
    }
    pub fn for_each_matching_line<F: FnMut(&[u8], usize)>(&self, buf: &[u8], mut on_line: F) {
        let (first, rest) = (&self.masks[0], &self.masks[1..]);
        first.for_each_matching_line(buf, |line, off| {
            if rest.iter().all(|m| m.matches(line)) {
                on_line(line, off);
            }
        });
    }
    pub fn for_each_matching_line_with_options<F: FnMut(LineMatch<'_>)>(
        &self,
        buf: &[u8],
        with_line_numbers: bool,
        mut on_match: F,
    ) {
        let (first, rest) = (&self.masks[0], &self.masks[1..]);
        first.for_each_matching_line_with_options(buf, with_line_numbers, |m| {
            if rest.iter().all(|mask| mask.matches(m.line)) {
                on_match(m);
            }
        });
    }
    pub fn par_for_each_matching_line_with_options<
        T: Send,
        F: Fn(LineMatch<'_>) -> Option<T> + Sync,
    >(
        &self,
        buf: &[u8],
        with_line_numbers: bool,
        map: F,
    ) -> Vec<T> {
        let (first, rest) = (&self.masks[0], &self.masks[1..]);
        first.par_for_each_matching_line_with_options(buf, with_line_numbers, |m| {
            rest.iter()
                .all(|mask| mask.matches(m.line))
                .then(|| map(m))
                .flatten()
        })
    }
    pub fn count_decided_lines(&self, buf: &[u8]) -> usize {
        if self.masks.len() == 1 {
            return self.masks[0].count_decided_lines(buf);
        }
        let mut cnt = 0usize;
        self.for_each_matching_line(buf, |_, _| cnt += 1);
        cnt
    }
    pub fn par_for_each_matching_line<T: Send, F: Fn(&[u8], usize) -> Option<T> + Sync>(
        &self,
        buf: &[u8],
        min_unit_bytes: usize,
        map: F,
    ) -> Vec<T> {
        let (first, rest) = (&self.masks[0], &self.masks[1..]);
        first.par_for_each_matching_line(buf, min_unit_bytes, |line, off| {
            rest.iter()
                .all(|m| m.matches(line))
                .then(|| map(line, off))
                .flatten()
        })
    }
    pub fn par_count_decided_lines(&self, buf: &[u8], min_unit_bytes: usize) -> usize {
        if self.masks.len() == 1 {
            return self.masks[0].par_count_decided_lines(buf, min_unit_bytes);
        }
        let unit = min_unit_bytes.max(64 * 1024);
        if buf.len() < unit * 2 {
            return self.count_decided_lines(buf);
        }
        let mut ranges = Vec::new();
        let mut start = 0usize;
        while start < buf.len() {
            let mut end = (start + unit).min(buf.len());
            if end < buf.len() {
                if let Some(nl) = memchr_newline(&buf[end..]) {
                    end += nl + 1;
                } else {
                    end = buf.len();
                }
            }
            ranges.push(start..end);
            start = end;
        }
        crate::pool::global_pool()
            .par_map_indexed(ranges.len(), 2, &|i, _: &mut ()| {
                self.count_decided_lines(&buf[ranges[i].clone()])
            })
            .into_iter()
            .sum()
    }
}
#[inline]
fn odd_backslashes(line: &[u8], pos: usize) -> bool {
    let mut k = pos;
    let mut count = 0usize;
    while k > 0 && line[k - 1] == b'\\' {
        count += 1;
        k -= 1;
    }
    (count & 1) == 1
}
#[inline]
fn key_starts_valid_field(line: &[u8], pos: usize, key_prefix: &[u8]) -> bool {
    if !key_prefix.starts_with(b"\"") {
        return true;
    }
    if odd_backslashes(line, pos) {
        return false;
    }
    let mut j = pos;
    while j > 0 && matches!(line[j - 1], b' ' | b'\t' | b'\r' | b'\n') {
        j -= 1;
    }
    j == 0 || matches!(line[j - 1], b'{' | b',')
}
#[inline]
fn next_key_val_start(line: &[u8], key_prefix: &[u8], from: usize) -> Option<(usize, usize)> {
    let klen = key_prefix.len();
    if klen == 0 || line.len() <= from + klen {
        return None;
    }
    let last_b = key_prefix[klen - 1];
    for i in from..line.len() - klen {
        if line[i + klen - 1] != last_b
            || line[i] != key_prefix[0]
            || &line[i..i + klen] != key_prefix
            || !key_starts_valid_field(line, i, key_prefix)
        {
            continue;
        }
        let mut j = i + klen;
        while j < line.len() && matches!(line[j], b' ' | b'\t') {
            j += 1;
        }
        if j < line.len() {
            return Some((i, j));
        }
    }
    None
}
#[inline]
fn is_json_delim(b: u8) -> bool {
    matches!(b, b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n')
}
#[inline]
fn extract_num_with<T>(
    line: &[u8],
    key_prefix: &[u8],
    mut parse_slice: impl FnMut(&[u8]) -> Option<T>,
) -> Option<T> {
    let mut from = 0usize;
    while let Some((i, j)) = next_key_val_start(line, key_prefix, from) {
        let mut end = j;
        while end < line.len() && !is_json_delim(line[end]) {
            end += 1;
        }
        if end > j
            && let Some(v) = parse_slice(&line[j..end])
        {
            return Some(v);
        }
        from = i + 1;
    }
    None
}
fn parse_signed_json_int(raw: &[u8], allow_neg: bool) -> Option<(bool, u64)> {
    let (neg, digits) = if allow_neg && raw.first() == Some(&b'-') {
        (true, &raw[1..])
    } else {
        (false, raw)
    };
    if digits.is_empty() || (digits.len() > 1 && digits[0] == b'0') {
        return None;
    }
    let mut acc = 0u64;
    let limit = if neg { (i64::MAX as u64) + 1 } else { u64::MAX };
    for &b in digits {
        if !b.is_ascii_digit() {
            return None;
        }
        acc = acc.checked_mul(10)?.checked_add(u64::from(b - b'0'))?;
        if acc > limit {
            return None;
        }
    }
    Some((neg, acc))
}
pub fn extract_u64_after_key(line: &[u8], key_prefix: &[u8]) -> Option<u64> {
    extract_num_with(line, key_prefix, |raw| {
        parse_signed_json_int(raw, false).map(|(_, v)| v)
    })
}
pub fn extract_i64_after_key(line: &[u8], key_prefix: &[u8]) -> Option<i64> {
    extract_num_with(line, key_prefix, |raw| {
        let (neg, v) = parse_signed_json_int(raw, true)?;
        if neg {
            if v == (i64::MAX as u64) + 1 {
                Some(i64::MIN)
            } else {
                Some(-(v as i64))
            }
        } else {
            i64::try_from(v).ok()
        }
    })
}
pub fn extract_f64_after_key(line: &[u8], key_prefix: &[u8]) -> Option<f64> {
    extract_num_with(line, key_prefix, |raw| {
        let mut tmp = [0u8; 64];
        if raw.len() >= tmp.len() {
            return None;
        }
        tmp[..raw.len()].copy_from_slice(raw);
        tmp[raw.len()] = b',';
        match crate::numparse::parse_number_ptr_bounded(&tmp[..=raw.len()], 0, raw.len() + 1)
            .ok()?
        {
            crate::Number::F64(f) if f.is_finite() => Some(f),
            crate::Number::I64(n) => Some(n as f64),
            crate::Number::U64(n) => Some(n as f64),
            _ => None,
        }
    })
}
pub fn extract_str_after_key<'a>(line: &'a [u8], key_prefix: &[u8]) -> Option<&'a str> {
    let mut from = 0usize;
    while let Some((i, j)) = next_key_val_start(line, key_prefix, from) {
        if line[j] == b'"' {
            let start = j + 1;
            let mut p = start;
            let mut escaped = false;
            while p < line.len() {
                let b = line[p];
                if b == b'\\' {
                    escaped = true;
                    break;
                }
                if b == b'"' {
                    return core::str::from_utf8(&line[start..p]).ok();
                }
                if b < 0x20 {
                    break;
                }
                p += 1;
            }
            if escaped {
                return None;
            }
        }
        from = i + 1;
    }
    None
}
#[cfg(test)]
mod tests {
    use super::*;
    fn branch_from(pfx: &[u8], tail: &[ByteClass]) -> MaskBranch {
        let mut t: Vec<ByteClass> = pfx.iter().map(|&b| ByteClass::byte(b)).collect();
        t.extend_from_slice(tail);
        MaskBranch::from_classes(&t).unwrap()
    }
    #[test]
    fn nibble_cover_matches_every_byte_and_refuses_gt8_rows() {
        for cls in [
            ByteClass::ascii_digit(),
            ByteClass::ascii_lower(),
            ByteClass::ascii_alnum(),
            ByteClass::from_bytes(b"{}[]:,\"\\\t\n\r "),
        ] {
            let (lo, hi) = compile_nibble_cover(&cls).expect("fits in <= 8 rows");
            (0..=255u8).for_each(|b| {
                assert_eq!(
                    (lo[(b & 0x0F) as usize] & hi[(b >> 4) as usize]) != 0,
                    cls.contains(b)
                )
            });
        }
        assert!(
            compile_nibble_cover(&(0..9u8).fold(ByteClass::empty(), |a, h| {
                a.union(&ByteClass::byte((h << 4) | h))
            }))
            .is_none()
        );
    }
    #[test]
    fn json_mask_simd_agrees_with_scalar_across_lengths_and_classes() {
        let mask = JsonMask::from_branches(
            std::vec![
                MaskBranch::literal(br#""status":"error""#).unwrap(),
                branch_from(br#""code":5"#, &[ByteClass::ascii_digit(); 2])
            ],
            false,
        )
        .unwrap();
        for pad in [0, 1, 7, 31, 63, 64, 65, 128, 250] {
            let mut buf = std::vec![b'x'; pad];
            buf.extend_from_slice(if pad > 10 {
                br#"{"code":503,"msg":"fail"}"#
            } else {
                br#"{"status":"error"}"#
            });
            buf.extend_from_slice(&[b'y'; 40]);
            let exp: Vec<usize> = (0..=buf.len().saturating_sub(mask.min_width()))
                .filter(|&p| mask.eval_scalar_at(&buf, p))
                .collect();
            assert_eq!(
                (mask.find_first(&buf), mask.matches(&buf)),
                (exp.first().copied(), !exp.is_empty())
            );
            #[cfg(all(
                any(target_arch = "x86_64", target_arch = "x86"),
                target_feature = "sse2"
            ))]
            if buf.len() >= 64 + mask.max_shift() {
                let chk = |w: u64| {
                    (0..64)
                        .for_each(|l| assert_eq!(((w >> l) & 1) != 0, mask.eval_scalar_at(&buf, l)))
                };
                #[cfg(target_arch = "x86_64")]
                if detect::avx512bw() {
                    chk(unsafe { mask.eval_block64_avx512(buf.as_ptr()) });
                }
                if detect::avx2() {
                    chk(unsafe { mask.eval_block64_avx2(buf.as_ptr()) });
                }
                if detect::ssse3() && detect::sse4_1() {
                    chk(unsafe { mask.eval_block64_sse42(buf.as_ptr()) });
                }
            }
        }
    }
    #[test]
    fn post_mask_line_cut_and_decides_deduplicate_lines() {
        let chk = |pat: &[u8], data: &[u8], want_ids: &[u64], want_cnt: usize| {
            let (mask, mut ids) = (JsonMask::literal(pat).unwrap(), Vec::new());
            assert!(mask.decides());
            mask.for_each_matching_line(data, |l, _| {
                if let Some(id) = extract_u64_after_key(l, br#""id":"#) {
                    ids.push(id);
                }
            });
            assert_eq!(
                (ids.as_slice(), mask.count_decided_lines(data)),
                (want_ids, want_cnt)
            );
        };
        let nd = b"{\"id\":1,\"status\":\"ok\"}\n{\"id\":2,\"status\":\"error\",\"alt\":\"\\\"status\\\":\\\"error\\\"\"}\n{\"id\":3,\"msg\":\"\\\"status\\\":\\\"error\\\"\",\"status\":\"ok\"}\n{\"id\":4,\"status\":\"error\"}";
        chk(br#""status":"error""#, nd, &[2, 4], 2);
        chk(
            br#""status""#,
            b"{\"id\":1,\"msg\":\"\\\"status\"}\n{\"id\":2,\"status\":\"ok\"}\n",
            &[1, 2],
            1,
        );
    }
    #[test]
    fn hoisted_mask_paths_agree_with_scalar_across_block_edges() {
        let single = JsonMask::literal(br#""status":"error""#).unwrap();
        let multi = JsonMask::from_branches(
            std::vec![
                MaskBranch::literal(br#""status":"error""#).unwrap(),
                MaskBranch::literal(br#""incident":"sev1""#).unwrap(),
                branch_from(
                    br#""latency":"#,
                    &[ByteClass::range(b'8', b'9'), ByteClass::ascii_digit()]
                )
            ],
            true,
        )
        .unwrap();
        for off in [62usize, 63, 64, 65, 126, 127, 128, 129, 255, 256, 257] {
            for (kind, payload) in [
                (0, br#"{"id":1,"status":"error"}"#.as_slice()),
                (1, br#"{"id":2,"incident":"sev1"}"#.as_slice()),
                (2, br#"{"id":3,"latency":95}"#.as_slice()),
            ] {
                let mut buf = std::vec![b' '; off + payload.len() + 96];
                buf[off..off + payload.len()].copy_from_slice(payload);
                buf[off - 1] = b'\n';
                buf[off + payload.len()] = b'\n';
                let want = (kind == 0).then_some(off + 8);
                assert_eq!(
                    (single.find_first(&buf), single.count_decided_lines(&buf)),
                    (want, usize::from(want.is_some()))
                );
                assert_eq!(
                    (multi.find_first(&buf), multi.count_decided_lines(&buf)),
                    (Some(off + 8), 1)
                );
            }
        }
    }
    #[test]
    fn to_query_sigs512_supports_mixed_branches_and_bails_on_short_branch() {
        use super::super::ngram::build_sig512;
        let b_lit = MaskBranch::literal(br#""status":"error""#).unwrap();
        let d = ByteClass::ascii_digit();
        let mask = JsonMask::from_branches(
            std::vec![
                b_lit.clone(),
                branch_from(br#""latency_us":89"#, &[d, d, ByteClass::from_bytes(b",}")])
            ],
            true,
        )
        .unwrap();
        let sigs = mask.to_query_sigs512().unwrap();
        assert_eq!(sigs.len(), 2);
        for s in [
            br#"{"id":1,"status":"error","latency_us":12}"#.as_slice(),
            br#"{"id":2,"status":"ok","latency_us":8942}"#.as_slice(),
            br#"{"id":3,"status":"ok","latency_us":8900,"x":1}"#.as_slice(),
        ] {
            assert!(mask.matches(s) && build_sig512(s).contains_any_query(&sigs));
        }
        let miss = br#"{"id":4,"status":"ok","latency_us":1200}"#;
        assert!(!mask.matches(miss) && !build_sig512(miss).contains_any_query(&sigs));
        assert!(
            JsonMask::from_branches(std::vec![b_lit, MaskBranch::literal(b"err").unwrap()], true)
                .unwrap()
                .to_query_sigs512()
                .is_none()
        );
    }
    #[test]
    fn from_branches_validates_width_and_shifts_and_scalar_eval_avoids_overflow() {
        for (singles, width) in [
            (std::vec![(0, b'a')], 0),
            (std::vec![(0, b'a')], 257),
            (std::vec![(4, b'a')], 4),
        ] {
            assert!(
                JsonMask::from_branches(
                    std::vec![MaskBranch {
                        singles,
                        classes: Vec::new(),
                        scalar_terms: Vec::new(),
                        width
                    }],
                    true
                )
                .is_none()
            );
        }
        assert!(
            !MaskBranch::literal(b"abcd")
                .unwrap()
                .eval_scalar_at(b"abcd", usize::MAX)
        );
    }
    #[test]
    fn dispatch_hit_and_extract_u64_edge_cases() {
        let mut hits = 0usize;
        JsonMask::literal(b" ")
            .unwrap()
            .for_each_matching_line(b"  {\"a\":1}\r\n", |l, off| {
                hits += 1;
                assert!(off < l.len());
            });
        assert_eq!(hits, 0);
        for (doc, want) in [
            (br#"{"id":0123}"#.as_slice(), None),
            (br#"{"id":123abc}"#.as_slice(), None),
            (br#"{"id":0}"#.as_slice(), Some(0)),
            (br#"{"msg":"\"id\":bad","id":42}"#.as_slice(), Some(42)),
            (br#"{"msg":"\"id\":999","id":42}"#.as_slice(), Some(42)),
        ] {
            assert_eq!(extract_u64_after_key(doc, br#""id":"#), want);
        }
        assert_eq!(
            extract_i64_after_key(
                br#"{"msg":"\"x\":-9","x":-9223372036854775808}"#,
                br#""x":"#
            ),
            Some(i64::MIN)
        );
        assert_eq!(extract_i64_after_key(br#"{"x":-0}"#, br#""x":"#), Some(0));
        assert_eq!(
            extract_f64_after_key(br#"{"msg":"\"v\":1.5","v":12.25,"t":"123abc"}"#, br#""v":"#),
            Some(12.25)
        );
        assert_eq!(extract_f64_after_key(br#"{"v":123abc}"#, br#""v":"#), None);
        assert_eq!(
            extract_str_after_key(br#"{"s":"hello"}"#, br#""s":"#),
            Some("hello")
        );
        assert_eq!(
            extract_str_after_key(br#"{"s":"esc\nline"}"#, br#""s":"#),
            None
        );
    }
    #[test]
    fn numeric_range_masks_and_and_mask_zero_false_negatives() {
        let strict_gt =
            JsonMask::numeric_range(br#""lat":"#, NumericRangeOp::Gt, 9400, false).unwrap();
        assert!(!strict_gt.decides());
        for hit in [
            br#"{"lat":9401}"#.as_slice(),
            br#"{"lat":10000}"#.as_slice(),
            br#"{"lat":1e5}"#.as_slice(),
            br#"{"lat":9.5e3}"#.as_slice(),
            br#"{"lat":94.5e2}"#.as_slice(),
        ] {
            assert!(
                strict_gt.matches(hit),
                "missed strict hit {}",
                std::str::from_utf8(hit).unwrap()
            );
        }
        for miss in [br#"{"lat":9400}"#.as_slice(), br#"{"lat":120}"#.as_slice()] {
            assert!(!strict_gt.matches(miss));
        }

        let plain_gt =
            JsonMask::numeric_range(br#""lat":"#, NumericRangeOp::Gt, 9400, true).unwrap();
        assert!(plain_gt.decides());
        assert!(plain_gt.matches(br#"{"lat":9401}"#) && !plain_gt.matches(br#"{"lat":9400}"#));

        let neg_lt = JsonMask::numeric_range(br#""t":"#, NumericRangeOp::Lt, -100, false).unwrap();
        assert!(neg_lt.matches(br#"{"t":-100.5}"#) && neg_lt.matches(br#"{"t":-1000}"#));
        assert!(!neg_lt.matches(br#"{"t":-99}"#) && !neg_lt.matches(br#"{"t":500}"#));

        let and_m = AndMask::from_masks(std::vec![
            JsonMask::literal(br#""st":"err""#).unwrap(),
            strict_gt.clone(),
        ])
        .unwrap();
        let corpus = br#"{"id":1,"st":"ok","lat":9999}
{"id":2,"st":"err","lat":120}
{"id":3,"st":"err","lat":9500}
{"id":4,"st":"err","lat":1e5}
"#;
        let mut ids = and_m.par_for_each_matching_line(corpus, 64 * 1024, |l, _| {
            extract_u64_after_key(l, br#""id":"#)
        });
        assert_eq!(ids, std::vec![3, 4]);
        assert_eq!(and_m.count_decided_lines(corpus), 2);
        assert_eq!(and_m.par_count_decided_lines(corpus, 64 * 1024), 2);
        ids.clear();
        and_m.for_each_matching_line(corpus, |l, _| {
            if let Some(id) = extract_u64_after_key(l, br#""id":"#) {
                ids.push(id);
            }
        });
        assert_eq!(ids, std::vec![3, 4]);
    }

    #[test]
    fn shared_bigram_2_and_3_arms_matches_scalar_oracle_across_boundaries_and_overlaps() {
        let masks = [
            // 2 arms with distinct pair_off & overlapping tokens (`qz` vs `xw`)
            JsonMask::any_literal(&[b"aaaaaaa_qz_end", b"qz_short"]).unwrap(),
            JsonMask::any_literal(&[br#""status":"error""#, br"\u"]).unwrap(),
            // 3 arms with distinct pair_off, lengths, and overlapping matches
            JsonMask::any_literal(&[b"0123456789_qz_tail", b"qz_early", b"xx_wv_mid"]).unwrap(),
        ];
        let payloads: &[&[u8]] = &[
            // Overlap: `aaaaaaa_qz_end` starts BEFORE `qz_short`, while `qz_short`'s bigram is at +0
            b"aaaaaaa_qz_short_aaaaaaa_qz_end",
            // Arm 0 (`pair_off` ~ 11) starts at pos 0, Arm 1 (`pair_off` = 0) starts at pos 11
            b"0123456789_qz_tail",
            // Only arm 1
            b"prefix_qz_early_suffix",
            // Only arm 2
            b"prefix_xx_wv_mid_suffix",
            // Escape \u overlap
            br#"{"id":1,"s":"err\u006fr","status":"error"}"#,
            // No match (only partial single byte of bigram)
            b"aaaaaaa_q_only_x_only_w_only",
        ];

        for mask in &masks {
            assert!(mask.shared_bigram.is_some());
            for &pad in &[
                0usize, 1, 2, 15, 30, 31, 32, 33, 61, 62, 63, 64, 65, 66, 125, 126, 127, 128, 129,
                130, 253, 254, 255, 256, 257,
            ] {
                for &payload in payloads {
                    let mut buf = std::vec![b'.'; pad + payload.len() + 72];
                    if pad > 0 {
                        buf[pad - 1] = b'\n';
                    }
                    buf[pad..pad + payload.len()].copy_from_slice(payload);
                    buf[pad + payload.len()] = b'\n';

                    // Naive scalar oracle for find_first
                    let exp_first = (0..=buf.len().saturating_sub(mask.min_width()))
                        .find(|&p| mask.eval_scalar_at(&buf, p));
                    assert_eq!(
                        mask.find_first(&buf),
                        exp_first,
                        "find_first mismatch at pad={pad} payload={:?}",
                        std::str::from_utf8(payload)
                    );

                    // Naive scalar oracle for matching lines (with line_number)
                    let mut exp_lines = Vec::new();
                    let mut line_start = 0usize;
                    let mut line_no = 1usize;
                    while line_start < buf.len() {
                        let line_end = buf[line_start..]
                            .iter()
                            .position(|&b| b == b'\n')
                            .map_or(buf.len(), |r| line_start + r);
                        let mut s = line_start;
                        let mut e = line_end;
                        if e > s && buf[e - 1] == b'\r' {
                            e -= 1;
                        }
                        while s < e && matches!(buf[s], b' ' | b'\t') {
                            s += 1;
                        }
                        if let Some(hit) = (s..e).find(|&p| mask.eval_scalar_at(&buf, p)) {
                            exp_lines.push((buf[s..e].to_vec(), hit - s, s, line_no));
                        }
                        line_start = line_end + 1;
                        line_no += 1;
                    }

                    let mut got_plain = Vec::new();
                    mask.for_each_matching_line(&buf, |l, off| {
                        got_plain.push((l.to_vec(), off));
                    });
                    let exp_plain: Vec<_> = exp_lines
                        .iter()
                        .map(|(l, o, _, _)| (l.clone(), *o))
                        .collect();
                    assert_eq!(got_plain, exp_plain, "for_each_matching_line pad={pad}");
                    assert_eq!(mask.count_decided_lines(&buf), exp_lines.len());

                    let mut got_num = Vec::new();
                    mask.for_each_matching_line_with_options(&buf, true, |m| {
                        got_num.push((
                            m.line.to_vec(),
                            m.match_offset,
                            m.byte_offset,
                            m.line_number.unwrap(),
                        ));
                    });
                    assert_eq!(got_num, exp_lines, "numbered pad={pad}");

                    // Also explicitly test AVX2 path on x86_64 when supported
                    #[cfg(all(
                        any(target_arch = "x86_64", target_arch = "x86"),
                        target_feature = "sse2"
                    ))]
                    if detect::avx2() && buf.len() >= 65 {
                        let avx2_first = unsafe {
                            mask.scan_blocks_avx2::<true, false>(&buf, &mut |_, _| false)
                        };
                        assert_eq!(avx2_first, exp_first, "avx2 find_first pad={pad}");
                        let mut avx2_lines = Vec::new();
                        unsafe {
                            mask.scan_blocks_avx2::<false, false>(&buf, &mut |l, o| {
                                avx2_lines.push((l.to_vec(), o));
                                true
                            });
                        }
                        assert_eq!(avx2_lines, exp_plain, "avx2 lines pad={pad}");
                    }
                }
            }
        }
    }

    #[test]
    fn pos_zero_to_pos_gt_zero_line_numbers_and_parallel_order() {
        use std::fmt::Write as _;
        // > 600 KiB NDJSON so parallel 256 KiB chunking spawns multiple chunks!
        let mut nd = String::with_capacity(700 * 1024);
        let mut exp_single: Vec<(u64, usize)> = Vec::new();
        let mut exp_multi: Vec<(u64, usize)> = Vec::new();
        for i in 1..=14_000u64 {
            let line_no = i as usize;
            let status = if i % 1_700 == 42 || (10_000..10_008).contains(&i) {
                exp_single.push((i, line_no));
                exp_multi.push((i, line_no));
                "error"
            } else if i % 2_300 == 19 {
                exp_multi.push((i, line_no));
                "fatal"
            } else {
                "ok"
            };
            let _ = writeln!(
                nd,
                "{{\"id\":{i},\"status\":\"{status}\",\"pad\":\"abcdefghijklmnopqrstuvwxyz\"}}"
            );
        }
        let bytes = nd.as_bytes();
        assert!(bytes.len() > DEFAULT_PAR_CHUNK_BYTES * 2);

        let m_miss = JsonMask::literal(b"never_present_xyz").unwrap();
        let m_one = JsonMask::literal(br#""status":"error""#).unwrap();
        let m_two =
            JsonMask::any_literal(&[br#""status":"error""#, br#""status":"fatal""#]).unwrap();

        // 0-hit rare miss: sequential and parallel with line numbers
        assert!(
            m_miss
                .par_for_each_matching_line_with_options(bytes, true, |m| Some(m.line_number))
                .is_empty()
        );
        let mut miss_cnt = 0usize;
        m_miss.for_each_matching_line_with_options(bytes, true, |_| miss_cnt += 1);
        assert_eq!(miss_cnt, 0);

        for (mask, exp) in [(&m_one, &exp_single), (&m_two, &exp_multi)] {
            let mut seq_num = Vec::new();
            mask.for_each_matching_line_with_options(bytes, true, |m| {
                let id = extract_u64_after_key(m.line, br#""id":"#).unwrap();
                assert_eq!(&bytes[m.byte_offset..m.byte_offset + m.line.len()], m.line);
                seq_num.push((id, m.line_number.unwrap()));
            });
            assert_eq!(&seq_num, exp);

            let par_num = mask.par_for_each_matching_line_with_options(bytes, true, |m| {
                let id = extract_u64_after_key(m.line, br#""id":"#).unwrap();
                assert_eq!(&bytes[m.byte_offset..m.byte_offset + m.line.len()], m.line);
                Some((id, m.line_number.unwrap()))
            });
            assert_eq!(&par_num, exp);

            let par_no_num = mask.par_for_each_matching_line_with_options(bytes, false, |m| {
                assert_eq!(m.line_number, None);
                assert_eq!(&bytes[m.byte_offset..m.byte_offset + m.line.len()], m.line);
                extract_u64_after_key(m.line, br#""id":"#)
            });
            let exp_ids: Vec<u64> = exp.iter().map(|&(id, _)| id).collect();
            assert_eq!(par_no_num, exp_ids);
        }
    }

    #[test]
    fn fused_probe_doc_reject_matches_reference_across_arms_and_boundaries() {
        let masks = [
            JsonMask::literal(b"q").unwrap(),
            JsonMask::literal(b"nvme0_timeout").unwrap(),
            JsonMask::any_literal(&[b"nvme0_timeout", b"quorum_split"]).unwrap(),
            JsonMask::any_literal(&[b"nvme0_timeout", b"quorum_split", b"panic_wdog"]).unwrap(),
        ];
        for mask in &masks {
            assert!(mask.is_doc_prefilter_eligible());
            for len in [0usize, 1, 15, 63, 64, 65, 128, 255, 256, 260, 520] {
                // 1) Clean miss (no needle, no `\`) -> Rejectable
                let clean = std::vec![b'a'; len];
                assert_eq!(
                    mask.probe_doc_reject(&clean, b'\\'),
                    DocProbeOutcome::Rejectable,
                    "clean len={len}"
                );
                assert!(!mask.matches_or_has_byte(&clean, b'\\'));
                assert!(mask.can_reject_document_before_strip(&clean));

                // 2) Guard byte `\` placed at start, middle, and very end -> HasGuardByte
                for gpos in [0usize, len / 2, len.saturating_sub(1)] {
                    if gpos < len {
                        let mut with_g = clean.clone();
                        with_g[gpos] = b'\\';
                        assert_eq!(
                            mask.probe_doc_reject(&with_g, b'\\'),
                            DocProbeOutcome::HasGuardByte,
                            "guard at {gpos} len={len}"
                        );
                        assert!(mask.matches_or_has_byte(&with_g, b'\\'));
                        assert!(!mask.can_reject_document_before_strip(&with_g));
                    }
                }

                // 3) Needle placed near start / middle / end -> Matched
                let needle = if mask.min_width() == 1 {
                    b"q".as_slice()
                } else {
                    b"nvme0_timeout".as_slice()
                };
                if len >= needle.len() {
                    for npos in [0usize, (len - needle.len()) / 2, len - needle.len()] {
                        let mut with_n = clean.clone();
                        with_n[npos..npos + needle.len()].copy_from_slice(needle);
                        assert_eq!(
                            mask.probe_doc_reject(&with_n, b'\\'),
                            DocProbeOutcome::Matched,
                            "needle at {npos} len={len}"
                        );
                        assert!(mask.matches_or_has_byte(&with_n, b'\\'));
                        assert!(!mask.can_reject_document_before_strip(&with_n));
                    }
                }
            }
        }
    }
}
