// SPDX-License-Identifier: Apache-2.0

//! `JsonMask`: row-pattern nibble-cover SIMD prefilter, OR-of-ANDs branch evaluator, `decides` settlement, and `line_cut`.
use super::ngram::JsonSig512;
use super::prefilter::{JSON_PREFILTER_RANK, memchr_newline, memrchr_newline};
use std::vec::Vec;
crate::x86_sse2! { use {crate::detect, crate::x86_arch::__m256i as Avx2M256i}; }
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
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JsonMask {
    branches: Vec<MaskBranch>,
    decides: bool,
    min_width: usize,
    max_shift: usize,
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
                Self::handle_mask::<FIND_FIRST, FAST_COUNT, F>($buf, at, m, &mut $next_min, $on_hit)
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
        Some(Self {
            branches,
            decides,
            min_width,
            max_shift,
        })
    }
    crate::impl_methods!(
        #[inline] pub fn branches(&self) -> &[MaskBranch] => &self.branches;
        #[inline] pub fn decides(&self) -> bool => self.decides;
        #[inline] pub fn min_width(&self) -> usize => self.min_width;
        #[inline] pub fn max_shift(&self) -> usize => self.max_shift;
    );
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
        self.scan_buf::<true, false, _>(hay, &mut |_, _| false)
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
        self.scan_buf::<false, false, _>(buf, &mut |line, hit| {
            on_line(line, hit);
            true
        });
    }
    #[inline]
    pub fn count_decided_lines(&self, buf: &[u8]) -> usize {
        let mut count = 0usize;
        self.scan_buf::<false, true, _>(buf, &mut |_, _| {
            count += 1;
            true
        });
        count
    }
    /// Scan `buf` in parallel newline-aligned chunks, mapping each matching line in canonical order.
    pub fn par_for_each_matching_line<T: Send, F: Fn(&[u8], usize) -> Option<T> + Sync>(
        &self,
        buf: &[u8],
        min_unit_bytes: usize,
        map: F,
    ) -> Vec<T> {
        let unit = min_unit_bytes.max(64 * 1024);
        if buf.len() < unit * 2 {
            let mut out = Vec::new();
            self.for_each_matching_line(buf, |line, off| {
                if let Some(v) = map(line, off) {
                    out.push(v);
                }
            });
            return out;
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
        let pool = crate::pool::global_pool();
        let chunk_vecs: Vec<Vec<T>> = pool.par_map_indexed(ranges.len(), 2, &|i, _: &mut ()| {
            let mut local = Vec::new();
            self.for_each_matching_line(&buf[ranges[i].clone()], |line, off| {
                if let Some(v) = map(line, off) {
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
        out
    }
    /// Count matching lines in parallel across newline-aligned chunks.
    pub fn par_count_decided_lines(&self, buf: &[u8], min_unit_bytes: usize) -> usize {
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
    #[inline(always)]
    fn dispatch_hit_with_end<const FAST_COUNT: bool, F: FnMut(&[u8], usize) -> bool>(
        buf: &[u8],
        hit: usize,
        known_line_end: Option<usize>,
        next_min_pos: &mut usize,
        on_hit: &mut F,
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
    fn handle_mask<
        const FIND_FIRST: bool,
        const FAST_COUNT: bool,
        F: FnMut(&[u8], usize) -> bool,
    >(
        buf: &[u8],
        base_pos: usize,
        mut m: u64,
        next_min_pos: &mut usize,
        on_hit: &mut F,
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
                Self::dispatch_hit_with_end::<FAST_COUNT, F>(buf, hit, None, next_min_pos, on_hit);
            }
            m &= m.wrapping_sub(1);
        }
        None
    }
    #[allow(dead_code)]
    #[inline(always)]
    fn handle_mask_with_nl<
        const FIND_FIRST: bool,
        const FAST_COUNT: bool,
        F: FnMut(&[u8], usize) -> bool,
    >(
        buf: &[u8],
        base_pos: usize,
        mut m: u64,
        nl_mask: u64,
        next_min_pos: &mut usize,
        on_hit: &mut F,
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
                Self::dispatch_hit_with_end::<FAST_COUNT, F>(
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
    #[inline]
    fn scan_buf<const FIND_FIRST: bool, const FAST_COUNT: bool, F: FnMut(&[u8], usize) -> bool>(
        &self,
        buf: &[u8],
        on_hit: &mut F,
    ) -> Option<usize> {
        if buf.len() < self.min_width {
            return None;
        }
        let long = buf.len() >= 64 + self.max_shift;
        crate::dispatch_arch!(
            avx512(long) => unsafe { self.scan_blocks_avx512::<FIND_FIRST, FAST_COUNT, F>(buf, on_hit) },
            avx2(long) => unsafe { self.scan_blocks_avx2::<FIND_FIRST, FAST_COUNT, F>(buf, on_hit) },
            sse(long && detect::ssse3() && detect::sse4_1()) => unsafe { self.scan_blocks_64::<FIND_FIRST, FAST_COUNT, _>(buf, on_hit, |m, p| m.eval_block64_sse42(p)) },
            neon(long) => unsafe { self.scan_blocks_64::<FIND_FIRST, FAST_COUNT, _>(buf, on_hit, |m, p| m.eval_block64_neon(p)) },
            wasm(long) => unsafe { self.scan_blocks_64::<FIND_FIRST, FAST_COUNT, _>(buf, on_hit, |m, p| m.eval_block64_wasm(p)) },
            scalar => { let _ = long; self.scan_tail_scalar::<FIND_FIRST, FAST_COUNT, F>(buf, 0, 0, on_hit) },
        )
    }
    fn scan_tail_scalar<
        const FIND_FIRST: bool,
        const FAST_COUNT: bool,
        F: FnMut(&[u8], usize) -> bool,
    >(
        &self,
        buf: &[u8],
        mut pos: usize,
        mut next_min_pos: usize,
        on_hit: &mut F,
    ) -> Option<usize> {
        let end = buf.len().checked_sub(self.min_width).map(|v| v + 1)?;
        while pos < end {
            if self.eval_scalar_at(buf, pos) {
                if FIND_FIRST {
                    return Some(pos);
                }
                if pos >= next_min_pos {
                    Self::dispatch_hit_with_end::<FAST_COUNT, F>(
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
    unsafe fn scan_blocks_64<
        const FIND_FIRST: bool,
        const FAST_COUNT: bool,
        F: FnMut(&[u8], usize) -> bool,
    >(
        &self,
        buf: &[u8],
        on_hit: &mut F,
        eval_block: impl Fn(&Self, *const u8) -> u64,
    ) -> Option<usize> {
        let (mut at, mut next_min_pos, limit) = (0usize, 0usize, buf.len() - self.max_shift);
        while at + 64 <= limit {
            let m = eval_block(self, unsafe { buf.as_ptr().add(at) });
            if let Some(hit) = Self::handle_mask::<FIND_FIRST, FAST_COUNT, F>(
                buf,
                at,
                m,
                &mut next_min_pos,
                on_hit,
            ) {
                return Some(hit);
            }
            at = (at + 64).max(next_min_pos);
        }
        self.scan_tail_scalar::<FIND_FIRST, FAST_COUNT, F>(buf, at, next_min_pos, on_hit)
    }
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn confirm_single_or_mask<
        const FIND_FIRST: bool,
        const FAST_COUNT: bool,
        F: FnMut(&[u8], usize) -> bool,
    >(
        b: &MaskBranch,
        buf: &[u8],
        base: usize,
        m: u64,
        next_min_pos: &mut usize,
        on_hit: &mut F,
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
                Self::dispatch_hit_with_end::<FAST_COUNT, F>(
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
        Self::handle_mask_with_nl::<FIND_FIRST, FAST_COUNT, F>(
            buf,
            base,
            rm,
            nl_mask,
            next_min_pos,
            on_hit,
        )
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    #[target_feature(enable = "avx512f,avx512bw")]
    unsafe fn scan_blocks_avx512<
        const FIND_FIRST: bool,
        const FAST_COUNT: bool,
        F: FnMut(&[u8], usize) -> bool,
    >(
        &self,
        buf: &[u8],
        on_hit: &mut F,
    ) -> Option<usize> {
        use crate::x86_arch::*;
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
                            if let Some(h) = Self::confirm_single_or_mask::<FIND_FIRST, FAST_COUNT, F>(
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
                return self.scan_blocks_64::<FIND_FIRST, FAST_COUNT, _>(buf, on_hit, |m, p| {
                    m.eval_block64_avx512(p)
                });
            }
        }
        self.scan_tail_scalar::<FIND_FIRST, FAST_COUNT, F>(buf, at, next_min_pos, on_hit)
    }
    crate::x86_sse2! {
    #[target_feature(enable = "avx2")]
    unsafe fn scan_blocks_avx2<const FIND_FIRST: bool, const FAST_COUNT: bool, F: FnMut(&[u8], usize) -> bool>(&self, buf: &[u8], on_hit: &mut F) -> Option<usize> {
        use crate::x86_arch::*;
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
                            if let Some(h) = Self::confirm_single_or_mask::<FIND_FIRST, FAST_COUNT, F>(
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
                return self.scan_blocks_64::<FIND_FIRST, FAST_COUNT, _>(buf, on_hit, |m, p| m.eval_block64_avx2(p));
            }
        }
        self.scan_tail_scalar::<FIND_FIRST, FAST_COUNT, F>(buf, at, next_min_pos, on_hit)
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
}
