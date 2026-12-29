// SPDX-License-Identifier: AGPL-3.0-only

//! Structural JSON scanner: stage 1 of a two-stage parser (`#![no_std] + alloc` and `std`).
//!
//! Classifies 64-byte blocks with runtime-dispatched AVX-512 (VPCLMULQDQ/VBMI/VBMI2/BW),
//! AVX2 (+VPCLMULQDQ/BMI2), SSE4.2/SSSE3, ARM64 `NEON`+`AES`, WebAssembly `simd128`,
//! or 64-bit SWAR/scalar kernels.
use alloc::{vec, vec::Vec};
mod simd;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
pub use simd::scan_avx512;
#[allow(unused_imports)]
pub(crate) use simd::scan_step_pair128;
crate::x86_sse2! { pub use simd::{scan_avx2, scan_sse42}; pub(crate) use simd::prefix_xor_clmul; }
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
pub(crate) use simd::neon_movemask_bulk;
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
pub use simd::scan_neon;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub use simd::scan_wasm;
#[cfg(test)]
mod tests;
pub const CLASS_OTHER: u8 = 0;
pub const CLASS_STRUCTURAL: u8 = 1;
pub const CLASS_QUOTE: u8 = 2;
pub const CLASS_BACKSLASH: u8 = 3;
pub const CLASS_TABLE: [u8; 256] = {
    let (mut t, mut i) = ([0u8; 256], 0usize);
    while i < 256 {
        t[i] = class_of(i as u8);
        i += 1;
    }
    t
};
#[inline]
pub const fn class_of(b: u8) -> u8 {
    match b {
        b' ' | b'\t' | b'\n' | b'\r' | b'{' | b'}' | b'[' | b']' | b':' | b',' => CLASS_STRUCTURAL,
        b'"' => CLASS_QUOTE,
        b'\\' => CLASS_BACKSLASH,
        _ => CLASS_OTHER,
    }
}
#[inline]
pub const fn is_whitespace(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r')
}
#[allow(dead_code)]
pub(crate) const WS_SHUFTI: [u8; 16] = [
    b' ', 100, 100, 100, 17, 100, 113, 2, 100, b'\t', b'\n', 112, 100, b'\r', 100, 100,
];
#[allow(dead_code)]
pub(crate) const OP_SHUFTI: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, b':', b'{', b',', b'}', 0, 0];
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Classified16 {
    pub code: u32,
    pub whitespace: u16,
    pub backslash: u16,
}
pub fn classify16(bytes: &[u8; 16]) -> Classified16 {
    let mut out = Classified16::default();
    for (i, &b) in bytes.iter().enumerate() {
        out.code |= u32::from(CLASS_TABLE[b as usize]) << (2 * i);
        out.whitespace |= u16::from(is_whitespace(b)) << i;
        out.backslash |= u16::from(b == b'\\') << i;
    }
    out
}
pub const fn rect_bytes((lo, hi): ([u8; 16], [u8; 16])) -> [u8; 256] {
    let (mut out, mut b) = ([0u8; 256], 0usize);
    while b < 256 {
        out[b] = lo[b & 0x0F] & hi[b >> 4];
        b += 1;
    }
    out
}
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BitSet {
    words: Vec<u64>,
    len: usize,
    any: bool,
}
impl BitSet {
    pub fn with_len(len: usize) -> Self {
        Self {
            words: vec![0u64; len.div_ceil(64)],
            len,
            any: false,
        }
    }
    crate::impl_methods!(
        pub fn len(&self) -> usize => self.len;
        pub fn is_empty(&self) -> bool => !self.any;
        pub fn contains(&self, i: usize) -> bool => i < self.len && (self.words[i / 64] & (1u64 << (i % 64)) != 0);
        pub fn count_ones(&self) -> usize => self.words.iter().map(|w| w.count_ones() as usize).sum();
        pub fn words(&self) -> &[u64] => &self.words;
    );
    pub fn iter_set(&self) -> BitSetIter<'_> {
        BitSetIter {
            words: &self.words,
            word_idx: 0,
            current: self.words.first().copied().unwrap_or(0),
        }
    }
    fn set_word(&mut self, word: usize, w: u64) {
        self.words[word] = w;
        self.any |= w != 0;
    }
}
pub struct BitSetIter<'a> {
    words: &'a [u64],
    word_idx: usize,
    current: u64,
}
impl Iterator for BitSetIter<'_> {
    type Item = usize;
    fn next(&mut self) -> Option<usize> {
        while self.current == 0 {
            self.word_idx += 1;
            self.current = *self.words.get(self.word_idx)?;
        }
        let tz = self.current.trailing_zeros() as usize;
        self.current &= self.current.wrapping_sub(1);
        Some(self.word_idx * 64 + tz)
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StructuralIndex {
    pub structural: BitSet,
    pub quote: BitSet,
    pub len: usize,
    pub end_in_string: bool,
}
impl StructuralIndex {
    crate::impl_methods!(
        pub fn structural_positions(&self) -> impl Iterator<Item = usize> + '_ => self.structural.iter_set();
        pub fn quote_positions(&self) -> impl Iterator<Item = usize> + '_ => self.quote.iter_set();
    );
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Carry {
    pub in_string: bool,
    pub run: bool,
    pub parity: bool,
}
const ODD_BITS: u64 = 0xAAAA_AAAA_AAAA_AAAA;
#[inline(always)]
pub(crate) fn esc_parity_step(bs: u64, prev_escaped: &mut u64) -> u64 {
    let first = *prev_escaped;
    let pot = bs & !first;
    let term = ((pot << 1) | ODD_BITS).wrapping_sub(pot) ^ ODD_BITS;
    *prev_escaped = (term & bs) >> 63;
    term ^ (bs | first)
}
#[allow(dead_code)]
#[inline(always)]
pub(crate) fn esc_parity_free(bs: u64) -> (u64, u64, u64) {
    let term0 = ((bs << 1) | ODD_BITS).wrapping_sub(bs) ^ ODD_BITS;
    let esc_if_0 = term0 ^ bs;
    let carry_if_0 = (term0 & bs) >> 63;
    let flip = bs ^ bs.wrapping_add(1);
    (esc_if_0, carry_if_0, flip)
}
/// Compute escaped-byte masks across an adjacent 128-byte pair `(b0, b1)` with a 2-cycle
/// loop-carried recurrence (precomputing carry-free escape masks independently of `prev_escaped`).
#[allow(dead_code)]
#[inline(always)]
pub(crate) fn esc_parity_pair(b0: u64, b1: u64, prev_escaped: &mut u64) -> (u64, u64) {
    let (e0, c0, f0) = esc_parity_free(b0);
    let (e1, c1, f1) = esc_parity_free(b1);
    let pe0 = *prev_escaped;
    let esc0 = e0 ^ (0u64.wrapping_sub(pe0) & f0);
    let pe1 = c0 ^ (pe0 & u64::from(b0 == u64::MAX));
    let esc1 = e1 ^ (0u64.wrapping_sub(pe1) & f1);
    *prev_escaped = c1 ^ (pe1 & u64::from(b1 == u64::MAX));
    (esc0, esc1)
}
#[inline(always)]
pub(crate) fn compact_string_masks<F: Fn(u64) -> u64>(
    quote: u64,
    backslash: u64,
    carry: &mut Carry,
    prefix: F,
) -> (u64, u64, u64) {
    let first = u64::from(carry.run && carry.parity);
    let escaped = if backslash == 0 {
        (carry.run, carry.parity) = (false, false);
        first & quote
    } else {
        let mut pe = first;
        let esc = esc_parity_step(backslash, &mut pe);
        (carry.run, carry.parity) = ((backslash >> 63) == 1, pe == 1);
        esc & quote
    };
    let toggle = quote & !escaped;
    let in_string = prefix(toggle) ^ 0u64.wrapping_sub(u64::from(carry.in_string));
    carry.in_string = (in_string >> 63) == 1;
    (toggle, in_string, in_string & !toggle)
}
pub fn prefix_xor(mut x: u64) -> u64 {
    for s in [1, 2, 4, 8, 16, 32] {
        x ^= x << s;
    }
    x
}
pub fn has_avx2() -> bool {
    crate::detect::avx2()
}
pub fn has_avx2_pclmulqdq() -> bool {
    crate::detect::avx2() && crate::detect::pclmulqdq()
}
pub fn has_avx512_json() -> bool {
    crate::detect::avx512_json()
}
pub fn has_sse42() -> bool {
    crate::detect::sse42_json()
}
fn next_set_with(
    total_len: usize,
    n_words: usize,
    pos: usize,
    word_at: impl Fn(usize) -> u64,
) -> Option<usize> {
    if pos >= total_len || (pos >> 6) >= n_words {
        return None;
    }
    let (mut w_idx, mut w) = (pos >> 6, word_at(pos >> 6) & (!0u64 << (pos & 63)));
    while w == 0 {
        w_idx += 1;
        if w_idx >= n_words {
            return None;
        }
        w = word_at(w_idx);
    }
    Some((w_idx << 6) + w.trailing_zeros() as usize)
}
fn first_set_in_range(words: &[u64], start: usize, end: usize) -> Option<usize> {
    let end = end.min(words.len().saturating_mul(64));
    next_set_with(end, words.len(), start, |w| words[w]).filter(|&p| p < end)
}
#[inline(always)]
fn find_matching_close_with<const BMI2: bool>(
    total_len: usize,
    n_words: usize,
    open_pos: usize,
    open: &[u64],
    close: &[u64],
) -> Option<usize> {
    let start = open_pos.saturating_add(1);
    let mut w_idx = start >> 6;
    if start >= total_len || n_words == 0 || w_idx >= n_words {
        return None;
    }
    let lo_mask = !0u64 << (start & 63);
    let mut o = unsafe { *open.get_unchecked(w_idx) } & lo_mask;
    let mut c = unsafe { *close.get_unchecked(w_idx) } & lo_mask;
    if c != 0 && c.trailing_zeros() < o.trailing_zeros() {
        return Some((w_idx << 6) + c.trailing_zeros() as usize);
    }
    let mut depth = 1usize;
    loop {
        if (o | c) != 0 {
            let c_cnt = c.count_ones() as usize;
            if depth > c_cnt {
                depth = depth + o.count_ones() as usize - c_cnt;
            } else if depth == 1 && c_cnt == 1 {
                if c.trailing_zeros() < o.trailing_zeros() {
                    return Some((w_idx << 6) + c.trailing_zeros() as usize);
                }
                depth += o.count_ones() as usize - 1;
            } else {
                if depth == 1 && c != 0 && c.trailing_zeros() < o.trailing_zeros() {
                    return Some((w_idx << 6) + c.trailing_zeros() as usize);
                }
                #[cfg(target_arch = "x86_64")]
                if BMI2 && o == 0 {
                    return Some(
                        (w_idx << 6)
                            + unsafe { crate::x86_arch::_pdep_u64(1u64 << (depth - 1), c) }
                                .trailing_zeros() as usize,
                    );
                }
                let mut merged = o | c;
                while merged != 0 {
                    let b = merged.trailing_zeros();
                    merged &= merged.wrapping_sub(1);
                    if (o & (1u64 << b)) != 0 {
                        depth += 1;
                    } else {
                        depth -= 1;
                        if depth == 0 {
                            return Some((w_idx << 6) + b as usize);
                        }
                    }
                }
            }
        }
        w_idx += 1;
        if w_idx >= n_words {
            return None;
        }
        o = unsafe { *open.get_unchecked(w_idx) };
        c = unsafe { *close.get_unchecked(w_idx) };
    }
}
fn matching_close_dispatch(
    total_len: usize,
    n_words: usize,
    open_pos: usize,
    open: &[u64],
    close: &[u64],
) -> Option<usize> {
    #[cfg(target_arch = "x86_64")]
    if crate::detect::bmi2_popcnt() {
        #[target_feature(enable = "popcnt,bmi1,bmi2")]
        unsafe fn bmi(t: usize, n: usize, o: usize, op: &[u64], cl: &[u64]) -> Option<usize> {
            find_matching_close_with::<true>(t, n, o, op, cl)
        }
        return unsafe { bmi(total_len, n_words, open_pos, open, close) };
    }
    find_matching_close_with::<false>(total_len, n_words, open_pos, open, close)
}
#[inline(always)]
pub(crate) fn span_may_have_backslash(bs_block_bits: &[u64], cs: usize, close: usize) -> bool {
    if cs >= close || bs_block_bits.is_empty() {
        return false;
    }
    let (b0, b1) = (cs >> 6, (close - 1) >> 6);
    let (w0, w1) = (b0 >> 6, b1 >> 6);
    if w1 >= bs_block_bits.len() {
        return true;
    }
    if w0 == w1 {
        let mask = (!0u64 << (b0 & 63)) & (!0u64 >> (63 - (b1 & 63)));
        return (unsafe { *bs_block_bits.get_unchecked(w0) } & mask) != 0;
    }
    if (unsafe { *bs_block_bits.get_unchecked(w0) } & (!0u64 << (b0 & 63))) != 0 {
        return true;
    }
    for w in (w0 + 1)..w1 {
        if unsafe { *bs_block_bits.get_unchecked(w) } != 0 {
            return true;
        }
    }
    (unsafe { *bs_block_bits.get_unchecked(w1) } & (!0u64 >> (63 - (b1 & 63)))) != 0
}
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CompactIndex {
    pub tokens: Vec<u32>,
    pub bs_positions: Vec<u32>,
    pub(crate) bs_block_bits: Vec<u64>,
    pub quote_words: Vec<u64>,
    pub string_backslashes: Vec<u64>,
    pub ctrl_words: Vec<u64>,
    pub open_braces: Vec<u64>,
    pub close_braces: Vec<u64>,
    pub has_ctrl_error: bool,
    pub has_backslash: bool,
    pub has_non_ascii: bool,
    pub utf8_checked: bool,
    pub has_utf8_error: bool,
    pub end_in_string: bool,
    pub len: usize,
}
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CompactBitmasks {
    pub tokens_words: Vec<u64>,
    pub quote_words: Vec<u64>,
    pub string_backslashes: Vec<u64>,
    pub ctrl_words: Vec<u64>,
    pub open_braces: Vec<u64>,
    pub close_braces: Vec<u64>,
    pub has_ctrl_error: bool,
    pub has_backslash: bool,
    pub has_non_ascii: bool,
    pub utf8_checked: bool,
    pub has_utf8_error: bool,
    pub end_in_string: bool,
    pub len: usize,
}
macro_rules! impl_word_index {
    ($($t:ty),* $(,)?) => {$(impl $t {
        crate::impl_methods!(
            pub fn new() -> Self => Self::default();
            pub fn span_has_backslash(&self, start: usize, end: usize) -> bool => self.has_backslash && first_set_in_range(&self.string_backslashes, start, end).is_some();
            pub fn next_quote_after(&self, open: usize) -> Option<usize> => next_set_with(self.len, self.quote_words.len(), open.saturating_add(1), |w| self.quote_words[w]);
            pub fn span_first_ctrl(&self, start: usize, end: usize) -> Option<usize> => self.has_ctrl_error.then(|| first_set_in_range(&self.ctrl_words, start, end)).flatten();
        );
        #[inline(always)]
        fn reset_flags(&mut self) {
            (
                self.has_ctrl_error,
                self.has_backslash,
                self.has_non_ascii,
                self.utf8_checked,
                self.has_utf8_error,
                self.end_in_string,
                self.len,
            ) = (false, false, false, false, false, false, 0);
        }
        #[inline(always)]
        fn matching_close_open_close(&self, open_pos: usize) -> Option<usize> {
            let nw = self.open_braces.len().min(self.close_braces.len());
            matching_close_dispatch(self.len, nw, open_pos, &self.open_braces, &self.close_braces)
        }
    })*};
}
impl_word_index!(CompactIndex, CompactBitmasks);
impl CompactIndex {
    fn word_vecs_mut(&mut self) -> [&mut Vec<u64>; 5] {
        [
            &mut self.quote_words,
            &mut self.string_backslashes,
            &mut self.ctrl_words,
            &mut self.open_braces,
            &mut self.close_braces,
        ]
    }
    pub fn with_capacity(bytes_len: usize) -> Self {
        let mut s = Self {
            tokens: Vec::with_capacity((bytes_len / 4).clamp(256, 8 * 1024 * 1024)),
            ..Self::default()
        };
        s.word_vecs_mut()
            .into_iter()
            .for_each(|v| v.reserve(bytes_len.div_ceil(64)));
        s
    }
    pub(crate) fn with_capacity_for_tokens(bytes_len: usize) -> Self {
        Self {
            tokens: Vec::with_capacity((bytes_len / 4).clamp(256, 8 * 1024 * 1024)),
            ..Self::default()
        }
    }
    pub fn clear(&mut self) {
        self.tokens.clear();
        self.bs_positions.clear();
        self.bs_block_bits.clear();
        self.word_vecs_mut().into_iter().for_each(Vec::clear);
        self.reset_flags();
        self.utf8_checked = false;
        self.has_utf8_error = false;
    }
    /// Ensure `bytes` is valid UTF-8 using Stage-1's fused SIMD result when available,
    /// falling back to [`crate::utf8::validate_utf8_str`] only if `has_non_ascii && !utf8_checked`.
    #[inline]
    pub fn ensure_utf8_valid<'a>(
        &self,
        bytes: &'a [u8],
    ) -> Result<&'a str, crate::parser::JsonParseError> {
        if !self.has_non_ascii {
            // SAFETY: Stage 1 verified every byte has high bit 0 (pure ASCII).
            return Ok(unsafe { core::str::from_utf8_unchecked(bytes) });
        }
        if self.utf8_checked {
            if !self.has_utf8_error {
                // SAFETY: Stage 1 fused Keiser-Lemire SIMD UTF-8 checker verified all bytes.
                return Ok(unsafe { core::str::from_utf8_unchecked(bytes) });
            }
            return Err(crate::utf8::cold_utf8_error(bytes));
        }
        crate::utf8::validate_utf8_str(bytes)
    }
    pub(crate) fn reset_tokens_only_for_len(&mut self, len: usize) {
        self.clear();
        self.len = len;
        self.tokens.reserve(len.saturating_add(66));
        self.bs_block_bits
            .reserve(len.div_ceil(64).div_ceil(64).max(1));
    }
    pub fn skip_container_from(&self, open_tok_idx: usize, _bytes: &[u8]) -> Option<usize> {
        self.skip_container_span(open_tok_idx).map(|(_, next)| next)
    }
    pub(crate) fn write_token_sentinel(&mut self, sentinel: u32) {
        if self.tokens.capacity().saturating_sub(self.tokens.len()) < 2 {
            self.tokens.reserve(2);
        }
        unsafe {
            let p = self.tokens.as_mut_ptr().add(self.tokens.len());
            p.write(sentinel);
            p.add(1).write(sentinel);
        }
    }
    pub fn skip_container_span(&self, open_tok_idx: usize) -> Option<(usize, usize)> {
        let open_pos = *self.tokens.get(open_tok_idx)? as usize;
        let cpos = self.matching_close_open_close(open_pos)?;
        let (target, rest, mut step, mut lo) = (
            cpos as u32,
            &self.tokens[open_tok_idx + 1..],
            1usize,
            0usize,
        );
        for (k, &t) in rest.iter().take(4).enumerate() {
            if t == target {
                return Some((cpos, open_tok_idx + 1 + k + 1));
            }
            if t > target {
                return None;
            }
        }
        while lo + step < rest.len() && rest[lo + step] < target {
            lo += step;
            step <<= 1;
        }
        let rel = rest[lo..(lo + step + 1).min(rest.len())].partition_point(|&t| t < target);
        (lo + rel < rest.len() && rest[lo + rel] == target)
            .then_some((cpos, open_tok_idx + 1 + lo + rel + 1))
    }
}
impl CompactBitmasks {
    fn word_vecs_mut(&mut self) -> [&mut Vec<u64>; 6] {
        [
            &mut self.tokens_words,
            &mut self.quote_words,
            &mut self.string_backslashes,
            &mut self.ctrl_words,
            &mut self.open_braces,
            &mut self.close_braces,
        ]
    }
    pub fn with_capacity(bytes_len: usize) -> Self {
        let mut s = Self::default();
        s.word_vecs_mut()
            .into_iter()
            .for_each(|v| v.reserve(bytes_len.div_ceil(64)));
        s
    }
    pub fn clear(&mut self) {
        self.word_vecs_mut().into_iter().for_each(Vec::clear);
        self.reset_flags();
    }
    crate::impl_methods!(
        pub fn first_token(&self) -> Option<usize> => next_set_with(self.len, self.tokens_words.len(), 0, |w| self.tokens_words[w]);
        pub fn next_token_after(&self, pos: usize) -> Option<usize> => next_set_with(self.len, self.tokens_words.len(), pos.saturating_add(1), |w| self.tokens_words[w]);
        pub fn matching_close_byte(&self, open_pos: usize) -> Option<usize> => self.matching_close_open_close(open_pos);
    );
}
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SlimBitmasks {
    pub len: usize,
    pub num_blocks: usize,
    pub tokens: Vec<u64>,
    pub open: Vec<u64>,
    pub close: Vec<u64>,
    pub bs_block_bits: Vec<u64>,
    pub has_ctrl_error: bool,
    pub has_backslash: bool,
    pub has_non_ascii: bool,
    pub utf8_checked: bool,
    pub has_utf8_error: bool,
    pub end_in_string: bool,
}
impl SlimBitmasks {
    crate::impl_methods!(
        pub fn new() -> Self => Self::default();
        pub fn first_token(&self) -> Option<usize> => self.next_token_from(0);
        pub fn next_token_from(&self, pos: usize) -> Option<usize> => next_set_with(self.len, self.num_blocks, pos, |w| self.tokens[w]);
    );
    pub fn with_capacity(bytes_len: usize) -> Self {
        let n_blocks = bytes_len.div_ceil(64);
        Self {
            tokens: Vec::with_capacity(n_blocks),
            open: Vec::with_capacity(n_blocks),
            close: Vec::with_capacity(n_blocks),
            bs_block_bits: Vec::with_capacity(n_blocks.div_ceil(64)),
            ..Self::default()
        }
    }
    pub fn clear(&mut self) {
        self.tokens.clear();
        self.open.clear();
        self.close.clear();
        self.bs_block_bits.clear();
        (
            self.len,
            self.num_blocks,
            self.has_ctrl_error,
            self.has_backslash,
            self.has_non_ascii,
            self.utf8_checked,
            self.has_utf8_error,
            self.end_in_string,
        ) = (0, 0, false, false, false, false, false, false);
    }
    /// Ensure `bytes` is valid UTF-8 using Stage-1's fused SIMD check when available.
    #[inline]
    pub fn ensure_utf8_valid<'a>(
        &self,
        bytes: &'a [u8],
    ) -> Result<&'a str, crate::parser::JsonParseError> {
        if self.utf8_checked {
            if !self.has_utf8_error {
                return Ok(unsafe { core::str::from_utf8_unchecked(bytes) });
            }
            return Err(crate::utf8::cold_utf8_error(bytes));
        }
        if !self.has_non_ascii {
            return crate::utf8::validate_utf8_str(bytes);
        }
        crate::utf8::validate_utf8_str(bytes)
    }
    #[inline(always)]
    pub(crate) fn span_may_have_backslash(&self, start: usize, end: usize) -> bool {
        if !self.has_backslash || start >= end {
            return false;
        }
        let (w0, w1) = (start >> 6, (end - 1) >> 6);
        let b0 = (unsafe { *self.bs_block_bits.get_unchecked(w0 >> 6) } >> (w0 & 63)) & 1;
        if w0 == w1 {
            return b0 != 0;
        }
        if b0 != 0 {
            return true;
        }
        if w1 == w0 + 1 {
            return ((unsafe { *self.bs_block_bits.get_unchecked(w1 >> 6) } >> (w1 & 63)) & 1) != 0;
        }
        span_may_have_backslash(&self.bs_block_bits, start, end)
    }
    pub fn matching_close_byte(&self, open_pos: usize) -> Option<usize> {
        let nw = self.num_blocks.min(self.open.len()).min(self.close.len());
        matching_close_dispatch(self.len, nw, open_pos, &self.open, &self.close)
    }
}
#[inline(always)]
pub(crate) unsafe fn write_indices_scalar_ptr(tail: &mut *mut u32, idx: u32, mut bits: u64) {
    if bits == 0 {
        return;
    }
    let cnt = bits.count_ones() as usize;
    unsafe {
        let (mut ptr, next_tail) = (*tail, tail.add(cnt));
        while bits != 0 {
            for k in 0..4 {
                ptr.add(k).write(idx + bits.trailing_zeros());
                bits &= bits.wrapping_sub(1);
            }
            ptr = ptr.add(4);
        }
        *tail = next_tail;
    }
}
#[inline(always)]
#[allow(dead_code)]
pub(crate) unsafe fn write_indices_split32_ptr(tail: &mut *mut u32, idx: u32, bits: u64) {
    if bits == 0 {
        return;
    }
    let mut lo = bits as u32;
    let mut hi = (bits >> 32) as u32;
    let lo_cnt = lo.count_ones() as usize;
    let total = lo_cnt + hi.count_ones() as usize;
    unsafe {
        let mut p_lo = *tail;
        let mut p_hi = p_lo.add(lo_cnt);
        let next_tail = p_lo.add(total);
        while lo != 0 {
            p_lo.write(idx + lo.trailing_zeros());
            lo &= lo.wrapping_sub(1);
            p_lo = p_lo.add(1);
        }
        let idx_hi = idx + 32;
        while hi != 0 {
            p_hi.write(idx_hi + hi.trailing_zeros());
            hi &= hi.wrapping_sub(1);
            p_hi = p_hi.add(1);
        }
        *tail = next_tail;
    }
}
pub(crate) type RawBlock = ([u64; 7], bool);
pub(crate) type EmitBlock = ([u64; 6], bool);
#[allow(dead_code)]
#[inline(always)]
pub(crate) fn fold4(w0: u16, w1: u16, w2: u16, w3: u16) -> u64 {
    u64::from(w0) | (u64::from(w1) << 16) | (u64::from(w2) << 32) | (u64::from(w3) << 48)
}
#[allow(dead_code)]
#[inline(always)]
pub(crate) fn fold4_block(p: [[u16; 7]; 4], na: bool) -> RawBlock {
    (
        core::array::from_fn(|k| fold4(p[0][k], p[1][k], p[2][k], p[3][k])),
        na,
    )
}
#[allow(dead_code)]
#[inline(always)]
pub(crate) fn join2_block(lo: [u32; 7], hi: [u32; 7], na: bool) -> RawBlock {
    (
        core::array::from_fn(|k| lo[k] as u64 | ((hi[k] as u64) << 32)),
        na,
    )
}
pub(crate) trait TokEmitter {
    unsafe fn emit_tok(&mut self, tail: &mut *mut u32, idx: u32, bits: u64);
}
pub(crate) struct ScalarTokEmitter;
impl TokEmitter for ScalarTokEmitter {
    #[inline(always)]
    unsafe fn emit_tok(&mut self, tail: &mut *mut u32, idx: u32, bits: u64) {
        unsafe { write_indices_scalar_ptr(tail, idx, bits) };
    }
}
pub(crate) trait ScanSink {
    const IS_STRUCTURAL: bool;
    const NEEDS_BRACES: bool;
    const NEEDS_NON_ASCII: bool;
    const CHECK_U32: bool;
    fn push_block(&mut self, at: usize, blk: EmitBlock);
    #[inline(always)]
    unsafe fn push_block_with<E: TokEmitter>(
        &mut self,
        at: usize,
        blk: EmitBlock,
        _emit_tok: &mut E,
    ) {
        self.push_block(at, blk);
    }
    #[allow(dead_code)]
    #[inline(always)]
    fn note_non_ascii(&mut self, _has_non_ascii: bool) {}
    #[allow(dead_code)]
    #[inline(always)]
    fn note_utf8_validated(&mut self, _utf8_ok: bool) {}
    fn finish_with_sentinels(self, len: usize, end_in_string: bool, emit_sentinels: bool);
}
pub(crate) struct StructuralSink<'a> {
    dst: &'a mut Option<StructuralIndex>,
    structural: BitSet,
    quote: BitSet,
}
impl<'a> StructuralSink<'a> {
    pub(crate) fn new(dst: &'a mut Option<StructuralIndex>, len: usize) -> Self {
        Self {
            dst,
            structural: BitSet::with_len(len),
            quote: BitSet::with_len(len),
        }
    }
}
impl ScanSink for StructuralSink<'_> {
    const IS_STRUCTURAL: bool = true;
    const NEEDS_BRACES: bool = false;
    const NEEDS_NON_ASCII: bool = false;
    const CHECK_U32: bool = false;
    #[inline(always)]
    fn push_block(&mut self, at: usize, blk: EmitBlock) {
        let wi = at >> 6;
        self.structural.set_word(wi, blk.0[0]);
        self.quote.set_word(wi, blk.0[1]);
    }
    fn finish_with_sentinels(self, len: usize, end_in_string: bool, _emit_sentinels: bool) {
        *self.dst = Some(StructuralIndex {
            structural: self.structural,
            quote: self.quote,
            len,
            end_in_string,
        });
    }
}
pub(crate) struct CompactSink<
    'a,
    const WITH_WORDS: bool,
    const WITH_BRACES: bool,
    const TRACK_NON_ASCII: bool = WITH_WORDS,
> {
    out: &'a mut CompactIndex,
    tok_tail: *mut u32,
    bs_block_ptr: *mut u64,
    bs_word: u64,
    word_ptrs: [*mut u64; 5],
    bs_acc: u64,
    ctrl_acc: u64,
    non_ascii: bool,
    utf8_checked: bool,
    utf8_ok: bool,
}
impl<'a, const WITH_WORDS: bool, const WITH_BRACES: bool, const TRACK_NON_ASCII: bool>
    CompactSink<'a, WITH_WORDS, WITH_BRACES, TRACK_NON_ASCII>
{
    pub(crate) fn new(out: &'a mut CompactIndex, len: usize) -> Self {
        let mut word_ptrs = [core::ptr::null_mut(); 5];
        let mut bs_block_ptr = core::ptr::null_mut();
        if WITH_WORDS {
            out.clear();
            out.len = len;
            out.tokens.reserve(len.saturating_add(66));
            let nw = len.div_ceil(64);
            let n = if WITH_BRACES { 5 } else { 3 };
            for (slot, v) in word_ptrs[..n]
                .iter_mut()
                .zip(out.word_vecs_mut()[..n].iter_mut())
            {
                v.reserve(nw);
                *slot = v.as_mut_ptr();
            }
        } else {
            out.reset_tokens_only_for_len(len);
            bs_block_ptr = out.bs_block_bits.as_mut_ptr();
        }
        let tok_tail = out.tokens.as_mut_ptr();
        Self {
            out,
            tok_tail,
            bs_block_ptr,
            bs_word: 0,
            word_ptrs,
            bs_acc: 0,
            ctrl_acc: 0,
            non_ascii: false,
            utf8_checked: false,
            utf8_ok: true,
        }
    }
}
impl<const WITH_WORDS: bool, const WITH_BRACES: bool, const TRACK_NON_ASCII: bool> ScanSink
    for CompactSink<'_, WITH_WORDS, WITH_BRACES, TRACK_NON_ASCII>
{
    const IS_STRUCTURAL: bool = false;
    const NEEDS_BRACES: bool = WITH_BRACES;
    const NEEDS_NON_ASCII: bool = TRACK_NON_ASCII;
    const CHECK_U32: bool = true;
    #[inline(always)]
    fn push_block(&mut self, at: usize, blk: EmitBlock) {
        unsafe { self.push_block_with(at, blk, &mut ScalarTokEmitter) };
    }
    #[inline(always)]
    unsafe fn push_block_with<E: TokEmitter>(
        &mut self,
        at: usize,
        blk: EmitBlock,
        emit_tok: &mut E,
    ) {
        let ([t, q, sb, c, o, cl], na) = blk;
        self.ctrl_acc |= c;
        if TRACK_NON_ASCII {
            self.non_ascii |= na;
        }
        if WITH_WORDS {
            self.bs_acc |= sb;
            let wi = at >> 6;
            let words = [q, sb, c, o, cl];
            let n = if WITH_BRACES { 5 } else { 3 };
            for (i, &word) in words.iter().enumerate().take(n) {
                unsafe { *self.word_ptrs[i].add(wi) = word };
            }
        } else {
            self.bs_acc |= sb;
            let wi = at >> 6;
            let bit = wi & 63;
            self.bs_word |= u64::from(sb != 0) << bit;
            if bit == 63 {
                unsafe { *self.bs_block_ptr.add(wi >> 6) = self.bs_word };
                self.bs_word = 0;
            }
        }
        unsafe { emit_tok.emit_tok(&mut self.tok_tail, at as u32, t) };
    }
    #[inline(always)]
    fn note_non_ascii(&mut self, has_non_ascii: bool) {
        if TRACK_NON_ASCII {
            self.non_ascii |= has_non_ascii;
        }
    }
    #[inline(always)]
    fn note_utf8_validated(&mut self, utf8_ok: bool) {
        if TRACK_NON_ASCII {
            self.utf8_checked = true;
            self.utf8_ok &= utf8_ok;
        }
    }
    fn finish_with_sentinels(self, len: usize, end_in_string: bool, emit_sentinels: bool) {
        let (tok_len, nw) = (
            unsafe { self.tok_tail.offset_from(self.out.tokens.as_ptr()) as usize },
            len.div_ceil(64),
        );
        unsafe { self.out.tokens.set_len(tok_len) };
        (
            self.out.has_backslash,
            self.out.has_ctrl_error,
            self.out.end_in_string,
        ) = (self.bs_acc != 0, self.ctrl_acc != 0, end_in_string);
        if TRACK_NON_ASCII {
            self.out.has_non_ascii = self.non_ascii;
            if !self.non_ascii {
                self.out.utf8_checked = true;
                self.out.has_utf8_error = false;
            } else {
                self.out.utf8_checked = self.utf8_checked;
                self.out.has_utf8_error = self.utf8_checked && !self.utf8_ok;
            }
        }
        if WITH_WORDS {
            let n = if WITH_BRACES { 5 } else { 3 };
            self.out.word_vecs_mut()[..n]
                .iter_mut()
                .for_each(|v| unsafe { v.set_len(nw) });
        } else {
            let n_bs_words = nw.div_ceil(64);
            if (nw & 63) != 0 {
                unsafe { *self.bs_block_ptr.add(nw >> 6) = self.bs_word };
            }
            unsafe { self.out.bs_block_bits.set_len(n_bs_words) };
            if emit_sentinels {
                self.out.write_token_sentinel(len as u32);
            }
        }
    }
}
pub(crate) struct BitmasksSink<'a> {
    out: &'a mut CompactBitmasks,
    word_ptrs: [*mut u64; 6],
    bs_acc: u64,
    ctrl_acc: u64,
    non_ascii: bool,
    utf8_checked: bool,
    utf8_ok: bool,
}
impl<'a> BitmasksSink<'a> {
    pub(crate) fn new(out: &'a mut CompactBitmasks, len: usize) -> Self {
        out.clear();
        out.len = len;
        let nw = len.div_ceil(64);
        let mut word_ptrs = [core::ptr::null_mut(); 6];
        for (slot, v) in word_ptrs.iter_mut().zip(out.word_vecs_mut()) {
            v.reserve(nw);
            *slot = v.as_mut_ptr();
        }
        Self {
            out,
            word_ptrs,
            bs_acc: 0,
            ctrl_acc: 0,
            non_ascii: false,
            utf8_checked: false,
            utf8_ok: true,
        }
    }
}
impl ScanSink for BitmasksSink<'_> {
    const IS_STRUCTURAL: bool = false;
    const NEEDS_BRACES: bool = true;
    const NEEDS_NON_ASCII: bool = true;
    const CHECK_U32: bool = false;
    #[inline(always)]
    fn push_block(&mut self, at: usize, blk: EmitBlock) {
        let wi = at >> 6;
        (self.bs_acc, self.ctrl_acc, self.non_ascii) = (
            self.bs_acc | blk.0[2],
            self.ctrl_acc | blk.0[3],
            self.non_ascii | blk.1,
        );
        for (p, w) in self.word_ptrs.into_iter().zip(blk.0) {
            unsafe { *p.add(wi) = w };
        }
    }
    #[inline(always)]
    fn note_non_ascii(&mut self, has_non_ascii: bool) {
        self.non_ascii |= has_non_ascii;
    }
    #[inline(always)]
    fn note_utf8_validated(&mut self, utf8_ok: bool) {
        self.utf8_checked = true;
        self.utf8_ok &= utf8_ok;
    }
    fn finish_with_sentinels(self, len: usize, end_in_string: bool, _emit_sentinels: bool) {
        let nw = len.div_ceil(64);
        self.out
            .word_vecs_mut()
            .into_iter()
            .for_each(|v| unsafe { v.set_len(nw) });
        (
            self.out.has_backslash,
            self.out.has_ctrl_error,
            self.out.has_non_ascii,
            self.out.utf8_checked,
            self.out.has_utf8_error,
            self.out.end_in_string,
        ) = (
            self.bs_acc != 0,
            self.ctrl_acc != 0,
            self.non_ascii,
            self.utf8_checked,
            self.utf8_checked && !self.utf8_ok,
            end_in_string,
        );
    }
}
pub(crate) struct SlimSink<'a, const TRACK_NON_ASCII: bool = false> {
    out: &'a mut SlimBitmasks,
    tok_ptr: *mut u64,
    open_ptr: *mut u64,
    close_ptr: *mut u64,
    bs_ptr: *mut u64,
    bs_word: u64,
    bs_acc: u64,
    ctrl_acc: u64,
    non_ascii: bool,
    utf8_checked: bool,
    utf8_ok: bool,
}
impl<'a, const TRACK_NON_ASCII: bool> SlimSink<'a, TRACK_NON_ASCII> {
    pub(crate) fn new(out: &'a mut SlimBitmasks, len: usize) -> Self {
        out.clear();
        out.len = len;
        let n_blocks = len.div_ceil(64);
        out.tokens.reserve(n_blocks);
        out.open.reserve(n_blocks);
        out.close.reserve(n_blocks);
        out.bs_block_bits.reserve(n_blocks.div_ceil(64));
        let (tok_ptr, open_ptr, close_ptr, bs_ptr) = (
            out.tokens.as_mut_ptr(),
            out.open.as_mut_ptr(),
            out.close.as_mut_ptr(),
            out.bs_block_bits.as_mut_ptr(),
        );
        Self {
            out,
            tok_ptr,
            open_ptr,
            close_ptr,
            bs_ptr,
            bs_word: 0,
            bs_acc: 0,
            ctrl_acc: 0,
            non_ascii: false,
            utf8_checked: false,
            utf8_ok: true,
        }
    }
}
impl<const TRACK_NON_ASCII: bool> ScanSink for SlimSink<'_, TRACK_NON_ASCII> {
    const IS_STRUCTURAL: bool = false;
    const NEEDS_BRACES: bool = true;
    const NEEDS_NON_ASCII: bool = TRACK_NON_ASCII;
    const CHECK_U32: bool = false;
    #[inline(always)]
    fn push_block(&mut self, at: usize, blk: EmitBlock) {
        (self.bs_acc, self.ctrl_acc) = (self.bs_acc | blk.0[2], self.ctrl_acc | blk.0[3]);
        if TRACK_NON_ASCII {
            self.non_ascii |= blk.1;
        }
        let wi = at >> 6;
        unsafe {
            *self.tok_ptr.add(wi) = blk.0[0];
            *self.open_ptr.add(wi) = blk.0[4];
            *self.close_ptr.add(wi) = blk.0[5];
        }
        let bit = wi & 63;
        self.bs_word |= u64::from(blk.0[2] != 0) << bit;
        if bit == 63 {
            unsafe { *self.bs_ptr.add(wi >> 6) = self.bs_word };
            self.bs_word = 0;
        }
    }
    #[inline(always)]
    fn note_non_ascii(&mut self, has_non_ascii: bool) {
        if TRACK_NON_ASCII {
            self.non_ascii |= has_non_ascii;
        }
    }
    #[inline(always)]
    fn note_utf8_validated(&mut self, utf8_ok: bool) {
        if TRACK_NON_ASCII {
            self.utf8_checked = true;
            self.utf8_ok &= utf8_ok;
        }
    }
    fn finish_with_sentinels(self, len: usize, end_in_string: bool, _emit_sentinels: bool) {
        let n_blocks = len.div_ceil(64);
        if (n_blocks & 63) != 0 {
            unsafe { *self.bs_ptr.add(n_blocks >> 6) = self.bs_word };
        }
        unsafe {
            self.out.tokens.set_len(n_blocks);
            self.out.open.set_len(n_blocks);
            self.out.close.set_len(n_blocks);
            self.out.bs_block_bits.set_len(n_blocks.div_ceil(64));
        }
        self.out.num_blocks = n_blocks;
        (
            self.out.has_backslash,
            self.out.has_ctrl_error,
            self.out.end_in_string,
        ) = (self.bs_acc != 0, self.ctrl_acc != 0, end_in_string);
        if TRACK_NON_ASCII {
            self.out.has_non_ascii = self.non_ascii;
            if !self.non_ascii {
                self.out.utf8_checked = true;
                self.out.has_utf8_error = false;
            } else {
                self.out.utf8_checked = self.utf8_checked;
                self.out.has_utf8_error = self.utf8_checked && !self.utf8_ok;
            }
        }
    }
}
#[inline(always)]
#[allow(clippy::absurd_extreme_comparisons, dead_code)]
pub(crate) const fn len_fits_u32(len: usize) -> bool {
    len < u32::MAX as usize
}
#[inline(always)]
#[allow(dead_code)]
pub(crate) fn simd_emit_structural<S: ScanSink>(
    sink: &mut S,
    at: usize,
    raw: RawBlock,
    tg: u64,
    in_s: u64,
    vm: u64,
) {
    sink.push_block(
        at,
        (
            [
                (((raw.0[0] | raw.0[1]) & !in_s) | tg) & vm,
                tg & vm,
                0,
                0,
                0,
                0,
            ],
            false,
        ),
    );
}
#[inline(always)]
#[allow(clippy::too_many_arguments, dead_code)]
pub(crate) fn simd_emit_block<S: ScanSink, E: TokEmitter>(
    sink: &mut S,
    at: usize,
    raw: RawBlock,
    tg: u64,
    in_s: u64,
    vm: u64,
    prev_scalar: &mut u64,
    emit_tok: &mut E,
) {
    let ([ws, op, _, b, l, o, c], na) = raw;
    let sc = !(ws | op) & vm;
    let nqs = sc & !tg;
    let f = (nqs << 1) | *prev_scalar;
    *prev_scalar = nqs >> 63;
    let (tok, sb) = ((op | (sc & !f)) & !(in_s ^ tg) & vm, in_s & !tg);
    let (ob, cb) = if S::NEEDS_BRACES {
        (o & !in_s & vm, c & !in_s & vm)
    } else {
        (0, 0)
    };
    unsafe {
        sink.push_block_with(
            at,
            (
                [tok, tg & vm, b & sb & vm, l & sb & vm, ob, cb],
                S::NEEDS_NON_ASCII && na,
            ),
            emit_tok,
        )
    };
}
#[inline]
fn classify_block_scalar(chunk: &[u8]) -> RawBlock {
    let (mut ws, mut op, mut quote, mut bs, mut ctrl, mut ob, mut cb, mut na) =
        (0u64, 0, 0, 0, 0, 0, 0, false);
    for (i, &b) in chunk.iter().enumerate() {
        let bit = 1u64 << i;
        ctrl |= u64::from(b < 0x20) * bit;
        na |= b >= 0x80;
        match b {
            b' ' | b'\t' | b'\n' | b'\r' => ws |= bit,
            b'{' | b'[' => {
                op |= bit;
                ob |= bit;
            }
            b'}' | b']' => {
                op |= bit;
                cb |= bit;
            }
            b':' | b',' => op |= bit,
            b'"' => quote |= bit,
            b'\\' => bs |= bit,
            _ => {}
        }
    }
    ([ws, op, quote, bs, ctrl, ob, cb], na)
}
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_and_emit<S: ScanSink, E: TokEmitter>(
    sink: &mut S,
    at: usize,
    raw: RawBlock,
    valid_mask: u64,
    carry: &mut Carry,
    prev_scalar: &mut u64,
    prefix: impl Fn(u64) -> u64,
    emit_tok: &mut E,
) {
    let (tg, in_s, _) = compact_string_masks(raw.0[2], raw.0[3], carry, prefix);
    if S::IS_STRUCTURAL {
        simd_emit_structural(sink, at, raw, tg, in_s, valid_mask);
    } else {
        simd_emit_block(sink, at, raw, tg, in_s, valid_mask, prev_scalar, emit_tok);
    }
}
#[inline(always)]
#[allow(clippy::too_many_arguments, dead_code)]
pub(crate) fn finish_padded_tail<S: ScanSink, E: TokEmitter>(
    mut sink: S,
    bytes: &[u8],
    at: usize,
    mut carry: Carry,
    mut prev_scalar: u64,
    emit_sentinels: bool,
    classify64: impl FnOnce(*const u8) -> RawBlock,
    prefix: impl Fn(u64) -> u64,
    emit_tok: &mut E,
) {
    if at < bytes.len() {
        let (mut buf, rem) = ([b' '; 64], bytes.len() - at);
        unsafe { core::ptr::copy_nonoverlapping(bytes.as_ptr().add(at), buf.as_mut_ptr(), rem) };
        compute_and_emit(
            &mut sink,
            at,
            classify64(buf.as_ptr()),
            (1u64 << rem) - 1,
            &mut carry,
            &mut prev_scalar,
            prefix,
            emit_tok,
        );
    }
    sink.finish_with_sentinels(bytes.len(), carry.in_string, emit_sentinels);
}
fn scan_scalar_sink_seeded<S: ScanSink>(
    mut sink: S,
    bytes: &[u8],
    mut carry: Carry,
    mut prev_sc: u64,
    emit_sentinels: bool,
) {
    if S::CHECK_U32 {
        assert!(
            len_fits_u32(bytes.len()),
            "input length must be < u32::MAX for u32 token offsets"
        );
    }
    let mut at = 0usize;
    while at < bytes.len() {
        let (chunk, vm) = if at + 64 <= bytes.len() {
            (&bytes[at..at + 64], !0u64)
        } else {
            (&bytes[at..], (1u64 << (bytes.len() - at)) - 1)
        };
        compute_and_emit(
            &mut sink,
            at,
            classify_block_scalar(chunk),
            vm,
            &mut carry,
            &mut prev_sc,
            prefix_xor,
            &mut ScalarTokEmitter,
        );
        at += 64;
    }
    if S::NEEDS_NON_ASCII && emit_sentinels {
        sink.note_utf8_validated(core::str::from_utf8(bytes).is_ok());
    }
    sink.finish_with_sentinels(bytes.len(), carry.in_string, emit_sentinels);
}
fn scan_scalar_sink<S: ScanSink>(sink: S, bytes: &[u8]) {
    scan_scalar_sink_seeded(sink, bytes, Carry::default(), 0, true);
}
fn dispatch_scan_sink_seeded<S: ScanSink>(
    bytes: &[u8],
    sink: S,
    carry: Carry,
    psc: u64,
    emit_sentinels: bool,
) {
    if S::CHECK_U32 {
        assert!(
            len_fits_u32(bytes.len()),
            "input length must be < u32::MAX for u32 token offsets"
        );
    }
    crate::dispatch_arch! {
        avx512(has_avx512_json()) => unsafe {
            simd::avx512_scan_sink_seeded(bytes, sink, carry, psc, emit_sentinels)
        },
        avx512(crate::detect::pclmulqdq() && crate::detect::bmi2_popcnt()) => unsafe {
            simd::avx512bw_scan_sink(bytes, sink, carry, psc, emit_sentinels)
        },
        avx2(crate::detect::vpclmulqdq() && crate::detect::bmi2_popcnt()) => unsafe {
            simd::avx2_vpclmul_scan_sink_seeded(bytes, sink, carry, psc, emit_sentinels)
        },
        avx2(has_avx2_pclmulqdq()) => unsafe {
            simd::avx2_scan_sink_seeded(bytes, sink, carry, psc, emit_sentinels)
        },
        sse(has_sse42()) => unsafe {
            simd::sse42_scan_sink_seeded(bytes, sink, carry, psc, emit_sentinels)
        },
        neon(true) => simd::neon_scan_sink_seeded(bytes, sink, carry, psc, emit_sentinels),
        wasm(true) => simd::wasm_scan_sink_seeded(bytes, sink, carry, psc, emit_sentinels),
        scalar => scan_scalar_sink_seeded(sink, bytes, carry, psc, emit_sentinels),
    }
}
fn dispatch_scan_sink<S: ScanSink>(bytes: &[u8], sink: S) {
    dispatch_scan_sink_seeded(bytes, sink, Carry::default(), 0, true);
}
macro_rules! scan_mode_apis {
    ($(($fn_into:ident, $fn_scalar:ident, $out_ty:ty, $sink:expr)),* $(,)?) => {$(
        pub fn $fn_into(bytes: &[u8], out: &mut $out_ty) { dispatch_scan_sink(bytes, $sink(out, bytes.len())); }
        pub fn $fn_scalar(bytes: &[u8], out: &mut $out_ty) { scan_scalar_sink($sink(out, bytes.len()), bytes); }
    )*};
}
scan_mode_apis!(
    (
        scan_compact_into,
        scan_compact_scalar_into,
        CompactIndex,
        CompactSink::<true, true, true>::new
    ),
    (
        scan_compact_light_into,
        scan_compact_light_scalar_into,
        CompactIndex,
        CompactSink::<true, false, false>::new
    ),
    (
        scan_bitmasks_into,
        scan_bitmasks_scalar_into,
        CompactBitmasks,
        BitmasksSink::new
    ),
    (
        scan_tokens_only_into,
        scan_tokens_only_scalar_into,
        CompactIndex,
        CompactSink::<false, false, false>::new
    ),
    (
        scan_slim_bitmasks_into,
        scan_slim_bitmasks_scalar_into,
        SlimBitmasks,
        SlimSink::<false>::new
    ),
);
/// Scan 64-byte slim structural/brace bitmasks for raw `bytes`, fusing SIMD UTF-8 validation.
pub fn scan_slim_bitmasks_bytes_into(bytes: &[u8], out: &mut SlimBitmasks) {
    dispatch_scan_sink(bytes, SlimSink::<true>::new(out, bytes.len()));
}
#[allow(dead_code)]
pub fn scan_tokens_only_bytes_into(bytes: &[u8], out: &mut CompactIndex) {
    dispatch_scan_sink(
        bytes,
        CompactSink::<false, false, true>::new(out, bytes.len()),
    );
}
const PAR_STAGE1_MIN_BYTES: usize = 8 * 1024 * 1024;
#[allow(dead_code)]
#[inline]
const fn is_scalar_byte(b: u8) -> bool {
    !matches!(
        b,
        b' ' | b'\t' | b'\n' | b'\r' | b'{' | b'}' | b'[' | b']' | b':' | b','
    )
}
#[inline]
pub(crate) fn trailing_bs_parity(bytes: &[u8], end: usize) -> bool {
    let mut i = end;
    let mut cnt = 0usize;
    while i > 0 && bytes[i - 1] == b'\\' {
        i -= 1;
        cnt += 1;
    }
    (cnt & 1) != 0
}
#[allow(dead_code)]
#[inline]
pub(crate) fn seed_boundary_state(input: &[u8], chunk_start: usize) -> (bool, u64) {
    if chunk_start == 0 {
        return (false, 0);
    }
    let esc_parity = trailing_bs_parity(input, chunk_start);
    let last_b = input[chunk_start - 1];
    let psc = if last_b == b'"' {
        u64::from(trailing_bs_parity(input, chunk_start - 1))
    } else {
        u64::from(is_scalar_byte(last_b))
    };
    (esc_parity, psc)
}
#[inline]
pub(crate) fn par_4096_ranges(len: usize, threads: usize) -> Vec<(usize, usize)> {
    let n_chunks = threads.clamp(2, 64);
    let raw_step = (len / n_chunks).max(65_536);
    let step = (raw_step + 4095) & !4095;
    let mut ranges = Vec::with_capacity(len / step + 2);
    let mut start = 0usize;
    while start < len {
        let end = (start + step).min(len);
        ranges.push((start, end));
        start = end;
    }
    ranges
}
struct SlimSliceSink {
    tok_ptr: *mut u64,
    open_ptr: *mut u64,
    close_ptr: *mut u64,
    bs_ptr: *mut u64,
    bs_word: u64,
    bs_acc: u64,
    ctrl_acc: u64,
    meta_out: *mut (bool, bool, bool),
}
impl SlimSliceSink {
    #[inline]
    fn new(
        tok_ptr: *mut u64,
        open_ptr: *mut u64,
        close_ptr: *mut u64,
        bs_ptr: *mut u64,
        meta_out: *mut (bool, bool, bool),
    ) -> Self {
        Self {
            tok_ptr,
            open_ptr,
            close_ptr,
            bs_ptr,
            bs_word: 0,
            bs_acc: 0,
            ctrl_acc: 0,
            meta_out,
        }
    }
}
impl ScanSink for SlimSliceSink {
    const IS_STRUCTURAL: bool = false;
    const NEEDS_BRACES: bool = true;
    const NEEDS_NON_ASCII: bool = false;
    const CHECK_U32: bool = false;
    #[inline(always)]
    fn push_block(&mut self, at: usize, blk: EmitBlock) {
        (self.bs_acc, self.ctrl_acc) = (self.bs_acc | blk.0[2], self.ctrl_acc | blk.0[3]);
        let wi = at >> 6;
        // SAFETY: Caller partitioned `out` at 4096B boundaries so `[0..n_blocks)` in each chunk
        // maps to a unique, non-overlapping `[w_off..w_off + n_blocks)` range.
        unsafe {
            *self.tok_ptr.add(wi) = blk.0[0];
            *self.open_ptr.add(wi) = blk.0[4];
            *self.close_ptr.add(wi) = blk.0[5];
        }
        let bit = wi & 63;
        self.bs_word |= u64::from(blk.0[2] != 0) << bit;
        if bit == 63 {
            // SAFETY: `[w_off >> 6 .. (w_off + n_blocks).div_ceil(64))` is likewise disjoint per chunk.
            unsafe { *self.bs_ptr.add(wi >> 6) = self.bs_word };
            self.bs_word = 0;
        }
    }
    fn finish_with_sentinels(self, len: usize, end_in_string: bool, _emit_sentinels: bool) {
        let nb = len.div_ceil(64);
        if (nb & 63) != 0 {
            // SAFETY: trailing partial `bs_word` belongs exclusively to this chunk's `bs_off + (nb >> 6)`.
            unsafe { *self.bs_ptr.add(nb >> 6) = self.bs_word };
        }
        // SAFETY: `meta_out` points to the stack-local tuple inside `scan_one`.
        unsafe {
            *self.meta_out = (end_in_string, self.bs_acc != 0, self.ctrl_acc != 0);
        }
    }
}
#[derive(Clone, Copy)]
struct SharedOutPtrs {
    tok: *mut u64,
    open: *mut u64,
    close: *mut u64,
    bs: *mut u64,
}
// SAFETY: Workers only write to disjoint 4096B-aligned chunk word ranges derived from `ranges[k]`.
unsafe impl Sync for SharedOutPtrs {}
unsafe impl Send for SharedOutPtrs {}

const PAR_SLIM_MIN_BYTES: usize = 8 * 1024 * 1024;

#[allow(dead_code)]
pub(crate) fn scan_slim_bitmasks_par(input: &[u8], out: &mut SlimBitmasks) {
    scan_slim_bitmasks_par_min(input, out, PAR_SLIM_MIN_BYTES);
}

pub(crate) fn scan_slim_bitmasks_par_min(input: &[u8], out: &mut SlimBitmasks, min_bytes: usize) {
    use core::sync::atomic::{AtomicU8, Ordering};

    let n_threads = crate::pool::effective_threads();
    if input.len() < min_bytes || n_threads <= 1 {
        scan_slim_bitmasks_into(input, out);
        return;
    }
    let target_chunks = (input.len() / (512 * 1024)).clamp(2, n_threads.min(8));
    let raw_step = input.len() / target_chunks;
    let step = ((raw_step + 4095) & !4095).max(512 * 1024);
    let mut ranges = [(0usize, 0usize); 64];
    let mut n_chunks = 0usize;
    let mut off = 0usize;
    while off < input.len() && n_chunks < 64 {
        let end = (off + step).min(input.len());
        ranges[n_chunks] = (off, end);
        n_chunks += 1;
        off = end;
    }
    if n_chunks <= 1 {
        scan_slim_bitmasks_into(input, out);
        return;
    }
    let n_blocks = input.len().div_ceil(64);
    let n_bs = n_blocks.div_ceil(64);
    out.clear();
    out.len = input.len();
    out.num_blocks = n_blocks;
    out.tokens.clear();
    out.tokens.reserve(n_blocks);
    out.open.clear();
    out.open.reserve(n_blocks);
    out.close.clear();
    out.close.reserve(n_blocks);
    out.bs_block_bits.clear();
    out.bs_block_bits.reserve(n_bs);
    let ptrs = SharedOutPtrs {
        tok: out.tokens.as_mut_ptr(),
        open: out.open.as_mut_ptr(),
        close: out.close.as_mut_ptr(),
        bs: out.bs_block_bits.as_mut_ptr(),
    };
    let mut seeds = [(false, 0u64); 64];
    for i in 0..n_chunks {
        seeds[i] = seed_boundary_state(input, ranges[i].0);
    }
    #[allow(clippy::declare_interior_mutable_const)]
    const ZERO_U8: AtomicU8 = AtomicU8::new(0);
    let flags = [ZERO_U8; 64];
    let pool = crate::pool::global_pool();
    let scan_one = |k: usize, start_in_str: bool| {
        let p = ptrs;
        let (start, end) = ranges[k];
        let (esc_p, psc) = seeds[k];
        let w_off = start >> 6;
        let bs_off = start >> 12;
        let carry = Carry {
            in_string: start_in_str,
            run: esc_p,
            parity: esc_p,
        };
        let mut chunk_meta = (false, false, false);
        // SAFETY: `start` is a multiple of 4096 (`64 * 64`), so `w_off` and `bs_off` are chunk-disjoint.
        let sink = unsafe {
            SlimSliceSink::new(
                p.tok.add(w_off),
                p.open.add(w_off),
                p.close.add(w_off),
                p.bs.add(bs_off),
                &mut chunk_meta,
            )
        };
        dispatch_scan_sink_seeded(&input[start..end], sink, carry, psc, false);
        let bits =
            u8::from(chunk_meta.0) | (u8::from(chunk_meta.1) << 1) | (u8::from(chunk_meta.2) << 2);
        flags[k].store(bits, Ordering::Relaxed);
    };
    pool.scope_units(n_chunks, 2, &|_, k| scan_one(k, false));

    let mut running_in_str = false;
    let mut fixup_idx = [0usize; 64];
    let mut n_fix = 0usize;
    for (k, fl) in flags[..n_chunks].iter().enumerate() {
        if running_in_str {
            fixup_idx[n_fix] = k;
            n_fix += 1;
        }
        running_in_str ^= (fl.load(Ordering::Relaxed) & 1) != 0;
    }
    if n_fix > 0 {
        pool.scope_units(n_fix, 2, &|_, fi| scan_one(fixup_idx[fi], true));
    }
    let mut acc_flags = 0u8;
    for fl in &flags[..n_chunks] {
        acc_flags |= fl.load(Ordering::Relaxed);
    }
    // SAFETY: All `[0..n_blocks)` words in `tokens`/`open`/`close` and `[0..n_bs)` in `bs_block_bits`
    // have now been written by the chunk workers.
    unsafe {
        out.tokens.set_len(n_blocks);
        out.open.set_len(n_blocks);
        out.close.set_len(n_blocks);
        out.bs_block_bits.set_len(n_bs);
    }
    out.has_backslash = (acc_flags & 2) != 0;
    out.has_ctrl_error = (acc_flags & 4) != 0;
    out.end_in_string = running_in_str;
}
#[derive(Clone, Copy, Default)]
struct ChunkWordMeta {
    end_in_string: bool,
    has_bs: bool,
    has_ctrl: bool,
    non_ascii: bool,
    tok_cnt: usize,
}

#[derive(Clone, Copy)]
struct SharedTokWordPtrs {
    tok_words: *mut u64,
    bs_block_bits: *mut u64,
    meta: *mut ChunkWordMeta,
}
// SAFETY: Workers only write to disjoint 4096B-aligned chunk word/bs_block_bits ranges and disjoint `meta[k]`.
unsafe impl Sync for SharedTokWordPtrs {}
unsafe impl Send for SharedTokWordPtrs {}

#[derive(Clone, Copy)]
struct SharedU32OutPtrs {
    tokens: *mut u32,
}
// SAFETY: Pass-2 workers only write into disjoint prefix-summed `[off[k]..off[k+1])` regions.
unsafe impl Sync for SharedU32OutPtrs {}
unsafe impl Send for SharedU32OutPtrs {}

struct TokWordSliceSink<const TRACK_NON_ASCII: bool> {
    tok_ptr: *mut u64,
    bs_ptr: *mut u64,
    tok_cnt: usize,
    bs_acc: u64,
    bs_word: u64,
    ctrl_acc: u64,
    non_ascii: bool,
    meta_out: *mut ChunkWordMeta,
}

impl<const TRACK_NON_ASCII: bool> ScanSink for TokWordSliceSink<TRACK_NON_ASCII> {
    const IS_STRUCTURAL: bool = false;
    const NEEDS_BRACES: bool = false;
    const NEEDS_NON_ASCII: bool = TRACK_NON_ASCII;
    const CHECK_U32: bool = true;
    #[inline(always)]
    fn push_block(&mut self, at: usize, blk: EmitBlock) {
        let ([t, _q, sb, c, _o, _cl], na) = blk;
        self.ctrl_acc |= c;
        self.bs_acc |= sb;
        if TRACK_NON_ASCII {
            self.non_ascii |= na;
        }
        self.tok_cnt += t.count_ones() as usize;
        let wi = at >> 6;
        self.bs_word |= u64::from(sb != 0) << (wi & 63);
        // SAFETY: Chunk boundaries are 4096B aligned (`64 * 64`), so `wi` and `wi >> 6` belong solely to this chunk.
        unsafe {
            *self.tok_ptr.add(wi) = t;
            if (wi & 63) == 63 {
                *self.bs_ptr.add(wi >> 6) = self.bs_word;
                self.bs_word = 0;
            }
        }
    }
    #[inline(always)]
    fn note_non_ascii(&mut self, has_non_ascii: bool) {
        if TRACK_NON_ASCII {
            self.non_ascii |= has_non_ascii;
        }
    }
    fn finish_with_sentinels(self, len: usize, end_in_string: bool, _emit_sentinels: bool) {
        let nb = len.div_ceil(64);
        unsafe {
            if (nb & 63) != 0 {
                *self.bs_ptr.add(nb >> 6) = self.bs_word;
            }
            *self.meta_out = ChunkWordMeta {
                end_in_string,
                has_bs: self.bs_acc != 0,
                has_ctrl: self.ctrl_acc != 0,
                non_ascii: self.non_ascii,
                tok_cnt: self.tok_cnt,
            };
        }
    }
}

#[allow(dead_code)]
pub(crate) fn scan_compact_par<
    const WITH_WORDS: bool,
    const WITH_BRACES: bool,
    const TRACK_NON_ASCII: bool,
>(
    input: &[u8],
    out: &mut CompactIndex,
) {
    scan_compact_par_min::<WITH_WORDS, WITH_BRACES, TRACK_NON_ASCII>(
        input,
        out,
        PAR_STAGE1_MIN_BYTES,
    );
}

pub(crate) fn scan_compact_par_min<
    const WITH_WORDS: bool,
    const WITH_BRACES: bool,
    const TRACK_NON_ASCII: bool,
>(
    input: &[u8],
    out: &mut CompactIndex,
    min_bytes: usize,
) {
    let n_threads = crate::pool::effective_threads();
    if input.len() < min_bytes || n_threads <= 1 {
        dispatch_scan_sink(
            input,
            CompactSink::<WITH_WORDS, WITH_BRACES, TRACK_NON_ASCII>::new(out, input.len()),
        );
        return;
    }
    assert!(
        len_fits_u32(input.len()),
        "input length must be < u32::MAX for u32 token offsets"
    );

    if !WITH_WORDS && !WITH_BRACES {
        let target_chunks = (input.len() / (256 * 1024)).clamp(2, n_threads.min(16));
        let raw_step = input.len() / target_chunks;
        let step = ((raw_step + 4095) & !4095).max(256 * 1024);
        let mut ranges = [(0usize, 0usize); 64];
        let mut n_chunks = 0usize;
        let mut off = 0usize;
        while off < input.len() && n_chunks < 64 {
            let end = (off + step).min(input.len());
            ranges[n_chunks] = (off, end);
            n_chunks += 1;
            off = end;
        }
        if n_chunks <= 1 {
            dispatch_scan_sink(
                input,
                CompactSink::<false, false, TRACK_NON_ASCII>::new(out, input.len()),
            );
            return;
        }
        let n_blocks = input.len().div_ceil(64);
        let n_bs_words = n_blocks.div_ceil(64);
        out.clear();
        out.len = input.len();
        out.quote_words.reserve(n_blocks);
        out.bs_block_bits.reserve(n_bs_words);

        let mut meta = [ChunkWordMeta::default(); 64];
        let mut seeds = [(false, 0u64); 64];
        for i in 0..n_chunks {
            seeds[i] = seed_boundary_state(input, ranges[i].0);
        }
        let wptrs = SharedTokWordPtrs {
            tok_words: out.quote_words.as_mut_ptr(),
            bs_block_bits: out.bs_block_bits.as_mut_ptr(),
            meta: meta.as_mut_ptr(),
        };
        let pool = crate::pool::global_pool();
        let scan_words = |k: usize, start_in_str: bool| {
            let wp = wptrs;
            let (start, end) = ranges[k];
            let (esc_p, psc) = seeds[k];
            let w_off = start >> 6;
            let carry = Carry {
                in_string: start_in_str,
                run: esc_p,
                parity: esc_p,
            };
            // SAFETY: Chunks are 4096B aligned (`64 * 64`), so `w_off` and `w_off >> 6` ranges are strictly disjoint.
            let sink = unsafe {
                TokWordSliceSink::<TRACK_NON_ASCII> {
                    tok_ptr: wp.tok_words.add(w_off),
                    bs_ptr: wp.bs_block_bits.add(w_off >> 6),
                    tok_cnt: 0,
                    bs_acc: 0,
                    bs_word: 0,
                    ctrl_acc: 0,
                    non_ascii: false,
                    meta_out: wp.meta.add(k),
                }
            };
            dispatch_scan_sink_seeded(&input[start..end], sink, carry, psc, false);
        };
        pool.scope_units(n_chunks, 2, &|_, k| scan_words(k, false));

        let mut running_in_str = false;
        let mut fixup_idx = [0usize; 64];
        let mut n_fix = 0usize;
        for (k, m) in meta[..n_chunks].iter().enumerate() {
            if running_in_str {
                fixup_idx[n_fix] = k;
                n_fix += 1;
            }
            running_in_str ^= m.end_in_string;
        }
        if n_fix > 0 {
            pool.scope_units(n_fix, 2, &|_, fi| scan_words(fixup_idx[fi], true));
        }

        let mut tok_off = [0usize; 65];
        let (mut has_bs, mut has_ctrl, mut has_na) = (false, false, false);
        for (k, m) in meta[..n_chunks].iter().enumerate() {
            tok_off[k + 1] = tok_off[k] + m.tok_cnt;
            has_bs |= m.has_bs;
            has_ctrl |= m.has_ctrl;
            has_na |= m.non_ascii;
        }
        let total_toks = tok_off[n_chunks];
        out.tokens.reserve(total_toks + 66);

        let u32ptrs = SharedU32OutPtrs {
            tokens: out.tokens.as_mut_ptr(),
        };
        let meta_ref = &meta;
        let ranges_ref = &ranges;
        let tok_off_ref = &tok_off;
        pool.scope_units(n_chunks, 2, &|_, k| {
            let wp = wptrs;
            let up = u32ptrs;
            let m = meta_ref[k];
            let (start, end) = ranges_ref[k];
            let w_off = start >> 6;
            let w_len = (end - start).div_ceil(64);
            // SAFETY: Pass 1 wrote `wp.tok_words[w_off..w_off + w_len]` and Pass 2 writes strictly into disjoint `up.tokens[tok_off[k]..tok_off[k + 1]]`.
            let tw = unsafe { core::slice::from_raw_parts(wp.tok_words.add(w_off), w_len) };
            unsafe {
                simd::extract_words_to_u32(
                    tw,
                    start as u32,
                    up.tokens.add(tok_off_ref[k]),
                    m.tok_cnt,
                );
            }
        });

        // SAFETY: All `total_toks` and `n_bs_words` elements have been written across chunks.
        unsafe {
            out.tokens.set_len(total_toks);
            out.bs_block_bits.set_len(n_bs_words);
        }
        out.has_backslash = has_bs;
        out.has_ctrl_error = has_ctrl;
        out.end_in_string = running_in_str;
        if TRACK_NON_ASCII {
            out.has_non_ascii = has_na;
        }
        out.write_token_sentinel(input.len() as u32);
        return;
    }

    let ranges = par_4096_ranges(input.len(), n_threads);
    if ranges.len() <= 1 {
        dispatch_scan_sink(
            input,
            CompactSink::<WITH_WORDS, WITH_BRACES, TRACK_NON_ASCII>::new(out, input.len()),
        );
        return;
    }
    let seeds: Vec<(bool, u64)> = ranges
        .iter()
        .map(|&(s, _)| seed_boundary_state(input, s))
        .collect();
    let pool = crate::pool::global_pool();
    let mut chunks: Vec<CompactIndex> = pool.par_map_indexed(ranges.len(), 2, &|k, _: &mut ()| {
        let (start, end) = ranges[k];
        let (esc_p, psc) = seeds[k];
        let mut idx = CompactIndex::new();
        let carry = Carry {
            in_string: false,
            run: esc_p,
            parity: esc_p,
        };
        dispatch_scan_sink_seeded(
            &input[start..end],
            CompactSink::<WITH_WORDS, WITH_BRACES, TRACK_NON_ASCII>::new(&mut idx, end - start),
            carry,
            psc,
            false,
        );
        idx
    });
    let mut true_start_in_str = vec![false; ranges.len()];
    let mut running_in_str = false;
    for k in 0..chunks.len() {
        true_start_in_str[k] = running_in_str;
        running_in_str ^= chunks[k].end_in_string;
    }
    let fixups: Vec<usize> = true_start_in_str
        .iter()
        .enumerate()
        .filter_map(|(k, &b)| b.then_some(k))
        .collect();
    if !fixups.is_empty() {
        let fixed = pool.par_map_indexed(fixups.len(), 2, &|fi, _: &mut ()| {
            let k = fixups[fi];
            let (start, end) = ranges[k];
            let (esc_p, psc) = seeds[k];
            let mut idx = CompactIndex::new();
            let carry = Carry {
                in_string: true,
                run: esc_p,
                parity: esc_p,
            };
            dispatch_scan_sink_seeded(
                &input[start..end],
                CompactSink::<WITH_WORDS, WITH_BRACES, TRACK_NON_ASCII>::new(&mut idx, end - start),
                carry,
                psc,
                false,
            );
            idx
        });
        for (&k, idx) in fixups.iter().zip(fixed) {
            chunks[k] = idx;
        }
    }
    out.clear();
    out.len = input.len();
    let total_toks: usize = chunks.iter().map(|c| c.tokens.len()).sum();
    out.tokens.reserve(total_toks + 2);
    if !WITH_WORDS {
        let total_bs: usize = chunks.iter().map(|c| c.bs_block_bits.len()).sum();
        out.bs_block_bits.reserve(total_bs);
    } else {
        let nw = input.len().div_ceil(64);
        let n = if WITH_BRACES { 5 } else { 3 };
        for v in out.word_vecs_mut()[..n].iter_mut() {
            v.reserve(nw);
        }
    }
    for (k, c) in chunks.iter().enumerate() {
        let base = ranges[k].0 as u32;
        out.tokens.extend(c.tokens.iter().map(|&t| t + base));
        if WITH_WORDS {
            out.quote_words.extend_from_slice(&c.quote_words);
            out.string_backslashes
                .extend_from_slice(&c.string_backslashes);
            out.ctrl_words.extend_from_slice(&c.ctrl_words);
            if WITH_BRACES {
                out.open_braces.extend_from_slice(&c.open_braces);
                out.close_braces.extend_from_slice(&c.close_braces);
            }
        } else {
            out.bs_block_bits.extend_from_slice(&c.bs_block_bits);
        }
        out.has_backslash |= c.has_backslash;
        out.has_ctrl_error |= c.has_ctrl_error;
        if TRACK_NON_ASCII {
            out.has_non_ascii |= c.has_non_ascii;
        }
    }
    out.end_in_string = running_in_str;
    if !WITH_WORDS {
        out.write_token_sentinel(input.len() as u32);
    }
}
pub fn scan(bytes: &[u8]) -> StructuralIndex {
    let mut out = None;
    dispatch_scan_sink(bytes, StructuralSink::new(&mut out, bytes.len()));
    out.unwrap()
}
pub fn scan_scalar(bytes: &[u8]) -> StructuralIndex {
    let mut out = None;
    scan_scalar_sink(StructuralSink::new(&mut out, bytes.len()), bytes);
    out.unwrap()
}
#[inline(always)]
fn swar_eq8(w: u64, c: u8) -> u64 {
    let x = w ^ (0x0101_0101_0101_0101u64 * u64::from(c));
    let low = (x & 0x7F7F_7F7F_7F7F_7F7F).wrapping_add(0x7F7F_7F7F_7F7F_7F7F);
    !(low | x | 0x7F7F_7F7F_7F7F_7F7F)
}
fn classify_block_swar64(bytes: &[u8]) -> RawBlock {
    let (mut buf, rem) = ([b' '; 64], bytes.len().min(64));
    buf[..rem].copy_from_slice(&bytes[..rem]);
    let (mut ws, mut op, mut quote, mut bs, mut ctrl, mut ob, mut cb, mut na) =
        (0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    for lane in 0..8usize {
        let w = u64::from_le_bytes(buf[lane * 8..lane * 8 + 8].try_into().unwrap());
        let msb = w & 0x8080_8080_8080_8080;
        na |= msb;
        let low7 = !msb & 0x8080_8080_8080_8080;
        let is_ctrl = ((w & 0x7F7F_7F7F_7F7F_7F7F).wrapping_add(0x6060_6060_6060_6060))
            & 0x8080_8080_8080_8080;
        let c_m = !is_ctrl & low7;
        let w_m = swar_eq8(w, b' ') | swar_eq8(w, b'\t') | swar_eq8(w, b'\n') | swar_eq8(w, b'\r');
        let q_m = swar_eq8(w, b'"');
        let b_m = swar_eq8(w, b'\\');
        let ob_m = swar_eq8(w, b'{') | swar_eq8(w, b'[');
        let cb_m = swar_eq8(w, b'}') | swar_eq8(w, b']');
        let o_m = ob_m | cb_m | swar_eq8(w, b':') | swar_eq8(w, b',');
        let pack = |m: u64| -> u64 { ((m >> 7).wrapping_mul(0x0102_0408_1020_4080)) >> 56 };
        let sh = lane * 8;
        ws |= pack(w_m) << sh;
        op |= pack(o_m) << sh;
        quote |= pack(q_m) << sh;
        bs |= pack(b_m) << sh;
        ctrl |= pack(c_m) << sh;
        ob |= pack(ob_m) << sh;
        cb |= pack(cb_m) << sh;
    }
    ([ws, op, quote, bs, ctrl, ob, cb], na != 0)
}
/// 8-byte SWAR bit-parallel structural scanner.
pub fn scan_swar(bytes: &[u8]) -> StructuralIndex {
    let mut out = None;
    let mut sink = StructuralSink::new(&mut out, bytes.len());
    let (mut carry, mut psc, mut at) = (Carry::default(), 0u64, 0usize);
    while at < bytes.len() {
        let end = (at + 64).min(bytes.len());
        let vm = if end - at == 64 {
            !0u64
        } else {
            (1u64 << (end - at)) - 1
        };
        compute_and_emit(
            &mut sink,
            at,
            classify_block_swar64(&bytes[at..end]),
            vm,
            &mut carry,
            &mut psc,
            prefix_xor,
            &mut ScalarTokEmitter,
        );
        at += 64;
    }
    sink.finish_with_sentinels(bytes.len(), carry.in_string, true);
    out.unwrap()
}
crate::x86_sse2! {
    pub fn classify16_avx2(bytes: &[u8; 16]) -> Classified16 { if has_avx2() { unsafe { simd::classify16_avx2_inner(bytes) } } else { classify16(bytes) } }
}
