// SPDX-License-Identifier: AGPL-3.0-only

//! Flat [`Tape`] (borrowed zero-copy, 8-byte words) and [`FlatArena`] (owned SOA DOM) parsers (`#![no_std] + alloc` and `std`).
//!
//! ```rust
//! use tanukijson::{parse_tape, parse_tape_into, JsonParseError, ParserScratch, Tape};
//!
//! let tape = parse_tape(r#"{"a":1,"b":"ok"}"#)?;
//! assert_eq!(tape.root().get("a").and_then(|v| v.as_i64()), Some(1));
//! assert_eq!(tape.root().to_json_string(), r#"{"a":1,"b":"ok"}"#);
//!
//! let mut scratch = ParserScratch::with_capacity(64);
//! let mut tape = Tape::new();
//! parse_tape_into(r#"[10,20]"#, &mut scratch, &mut tape)?;
//! assert_eq!(tape.root().get_index(1).and_then(|v| v.as_i64()), Some(20));
//! # Ok::<(), JsonParseError>(())
//! ```
use crate::index_parser::{
    ParserScratch, SIMPLE_ESCAPE_LUT, decode_unicode_escape_to_ptr, error_at, error_at_static,
    find_backslash_swar, find_ctrl_swar, stage1_scan_bytes, stage1_scan_tokens,
    write_utf8_bmp3_ptr,
};
use crate::intern::{KnownKey, StringIndex, hash_bytes_seeded, process_seeds};
use crate::json_scan::{self, CompactIndex};
use crate::numparse::{parse_number_into_tape_cold, parse_number_into_tape_fast};
use crate::parser::JsonParseError;
use crate::value::Number;
use alloc::{format, string::String, vec::Vec};
use core::{fmt, mem::MaybeUninit, str};
const MAX_DEPTH: usize = 128;
const HEX_LUT: [u8; 256] = {
    let mut t = [0xFFu8; 256];
    let mut i = 0u8;
    while i < 10 {
        t[(b'0' + i) as usize] = i;
        i += 1;
    }
    let mut i = 0u8;
    while i < 6 {
        t[(b'A' + i) as usize] = 10 + i;
        t[(b'a' + i) as usize] = 10 + i;
        i += 1;
    }
    t
};
#[inline(always)]
unsafe fn hex4_fast(p: *const u8) -> Option<u32> {
    unsafe {
        let a = HEX_LUT[*p as usize];
        let b = HEX_LUT[*p.add(1) as usize];
        let c = HEX_LUT[*p.add(2) as usize];
        let d = HEX_LUT[*p.add(3) as usize];
        if (a | b | c | d) < 16 {
            Some((u32::from(a) << 12) | (u32::from(b) << 8) | (u32::from(c) << 4) | u32::from(d))
        } else {
            None
        }
    }
}
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2")]
unsafe fn try_unescape_4u_avx2(p: *const u8, dst: *mut u8) -> bool {
    use crate::x86_arch::*;
    unsafe {
        let lo = _mm_loadu_si128(p as *const __m128i);
        let hi = _mm_loadu_si128(p.add(8) as *const __m128i);
        let v = _mm256_set_m128i(hi, lo);
        let shuf = _mm256_set_epi8(
            -1, -1, -1, -1, 11, 10, 5, 4, 15, 14, 13, 12, 9, 8, 7, 6, -1, -1, -1, -1, 7, 6, 1, 0,
            11, 10, 9, 8, 5, 4, 3, 2,
        );
        let s = _mm256_shuffle_epi8(v, shuf);
        let eq_bu = _mm256_cmpeq_epi16(s, _mm256_set1_epi16(0x755Cu16 as i16));
        let sl = _mm256_or_si256(s, _mm256_set1_epi8(0x20));
        let is_dig = _mm256_and_si256(
            _mm256_cmpgt_epi8(s, _mm256_set1_epi8(0x2F)),
            _mm256_cmpgt_epi8(_mm256_set1_epi8(0x3A), s),
        );
        let is_alp = _mm256_and_si256(
            _mm256_cmpgt_epi8(sl, _mm256_set1_epi8(0x60)),
            _mm256_cmpgt_epi8(_mm256_set1_epi8(0x67), sl),
        );
        let hex_ok = _mm256_or_si256(is_dig, is_alp);
        let m_hex = _mm256_movemask_epi8(hex_ok) as u32;
        let m_bu = _mm256_movemask_epi8(eq_bu) as u32;
        if (m_hex & 0x00FF_00FF) != 0x00FF_00FF || (m_bu & 0x0F00_0F00) != 0x0F00_0F00 {
            return false;
        }
        let nibs = _mm256_add_epi8(
            _mm256_and_si256(s, _mm256_set1_epi8(0x0F)),
            _mm256_and_si256(is_alp, _mm256_set1_epi8(0x09)),
        );
        let bytes_hl = _mm256_maddubs_epi16(nibs, _mm256_set1_epi16(0x0110u16 as i16));
        let cps = _mm256_madd_epi16(bytes_hl, _mm256_set1_epi32(0x0001_0100));
        let ge_800 = _mm256_cmpgt_epi32(cps, _mm256_set1_epi32(0x07FF));
        let is_surr = _mm256_cmpeq_epi32(
            _mm256_and_si256(cps, _mm256_set1_epi32(0xF800u32 as i32)),
            _mm256_set1_epi32(0xD800u32 as i32),
        );
        let bmp_ok = _mm256_andnot_si256(is_surr, ge_800);
        if (_mm256_movemask_epi8(bmp_ok) as u32 & 0x00FF_00FF) != 0x00FF_00FF {
            return false;
        }
        let b0 = _mm256_srli_epi32(cps, 12);
        let b1 = _mm256_slli_epi32(
            _mm256_and_si256(_mm256_srli_epi32(cps, 6), _mm256_set1_epi32(0x3F)),
            8,
        );
        let b2 = _mm256_slli_epi32(_mm256_and_si256(cps, _mm256_set1_epi32(0x3F)), 16);
        let utf8 = _mm256_or_si256(
            _mm256_or_si256(b0, b1),
            _mm256_or_si256(b2, _mm256_set1_epi32(0x0080_80E0u32 as i32)),
        );
        let pack3 = _mm256_set_epi8(
            -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 6, 5, 4, 2, 1, 0, -1, -1, -1, -1, -1, -1, -1,
            -1, -1, -1, 6, 5, 4, 2, 1, 0,
        );
        let packed = _mm256_shuffle_epi8(utf8, pack3);
        let p_lo = _mm256_extracti128_si256::<0>(packed);
        let p_hi = _mm256_extracti128_si256::<1>(packed);
        (dst as *mut u64).write_unaligned(_mm_cvtsi128_si64(p_lo) as u64);
        (dst.add(6) as *mut u64).write_unaligned(_mm_cvtsi128_si64(p_hi) as u64);
        true
    }
}
#[inline(always)]
unsafe fn unescape_span_core<const AVX2: bool>(
    bytes: &[u8],
    cs: usize,
    close: usize,
    first_bs: usize,
    out: &mut Vec<u8>,
) -> Result<(), JsonParseError> {
    let base_in = bytes.as_ptr();
    let mut dst = unsafe { out.as_mut_ptr().add(out.len()) };
    let head = first_bs - cs;
    if head > 0 {
        unsafe {
            core::ptr::copy_nonoverlapping(base_in.add(cs), dst, head);
            dst = dst.add(head);
        }
    }
    let mut pos = first_bs;
    'esc: loop {
        if pos + 1 >= close {
            return Err(error_at_static(bytes, pos, "Unterminated escape"));
        }
        let esc = unsafe { *base_in.add(pos + 1) };
        let mapped = SIMPLE_ESCAPE_LUT[esc as usize];
        if mapped != 0 {
            unsafe {
                dst.write(mapped);
                dst = dst.add(1);
            }
            pos += 2;
        } else if esc == b'u' {
            loop {
                #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
                if AVX2
                    && pos + 24 <= close
                    && unsafe { try_unescape_4u_avx2(base_in.add(pos), dst) }
                {
                    dst = unsafe { dst.add(12) };
                    pos += 24;
                    if !(pos + 2 <= close
                        && unsafe { *base_in.add(pos) == b'\\' && *base_in.add(pos + 1) == b'u' })
                    {
                        break;
                    }
                    continue;
                }
                if pos + 6 <= close
                    && let Some(cp) = unsafe { hex4_fast(base_in.add(pos + 2)) }
                    && !(0xD800..=0xDFFF).contains(&cp)
                {
                    dst = unsafe {
                        if cp >= 0x800 {
                            write_utf8_bmp3_ptr(dst, cp)
                        } else if cp < 0x80 {
                            dst.write(cp as u8);
                            dst.add(1)
                        } else {
                            dst.write((0xC0 | (cp >> 6)) as u8);
                            dst.add(1).write((0x80 | (cp & 0x3F)) as u8);
                            dst.add(2)
                        }
                    };
                    pos += 6;
                } else {
                    (dst, pos) =
                        unsafe { decode_unicode_escape_to_ptr(bytes, pos + 2, close, dst) }
                            .map_err(|(off, m)| error_at_static(bytes, off, m))?;
                }
                if !(pos + 2 <= close
                    && unsafe { *base_in.add(pos) == b'\\' && *base_in.add(pos + 1) == b'u' })
                {
                    break;
                }
            }
        } else {
            return Err(error_at_static(bytes, pos, "Invalid escape sequence"));
        }
        if AVX2 {
            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            unsafe {
                use crate::x86_arch::*;
                let bs_v = _mm256_set1_epi8(b'\\' as i8);
                while pos + 32 <= close {
                    let v = _mm256_loadu_si256(base_in.add(pos) as *const __m256i);
                    _mm256_storeu_si256(dst as *mut __m256i, v);
                    let m = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, bs_v)) as u32;
                    if m != 0 {
                        let rel = m.trailing_zeros() as usize;
                        dst = dst.add(rel);
                        pos += rel;
                        continue 'esc;
                    }
                    dst = dst.add(32);
                    pos += 32;
                }
            }
        }
        while pos + 8 <= close {
            let w = unsafe { (base_in.add(pos) as *const u64).read_unaligned() };
            unsafe { (dst as *mut u64).write_unaligned(w) };
            let eq = u64::from_le(w) ^ 0x5C5C_5C5C_5C5C_5C5C;
            let m = eq.wrapping_sub(0x0101_0101_0101_0101) & !eq & 0x8080_8080_8080_8080;
            if m != 0 {
                let rel = (m.trailing_zeros() >> 3) as usize;
                dst = unsafe { dst.add(rel) };
                pos += rel;
                continue 'esc;
            }
            dst = unsafe { dst.add(8) };
            pos += 8;
        }
        while pos < close {
            let ch = unsafe { *base_in.add(pos) };
            if ch == b'\\' {
                continue 'esc;
            }
            unsafe {
                dst.write(ch);
                dst = dst.add(1);
            }
            pos += 1;
        }
        break;
    }
    unsafe { out.set_len(dst.offset_from(out.as_ptr()) as usize) };
    Ok(())
}
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2")]
unsafe fn unescape_span_avx2(
    bytes: &[u8],
    cs: usize,
    close: usize,
    first_bs: usize,
    out: &mut Vec<u8>,
) -> Result<(), JsonParseError> {
    unsafe { unescape_span_core::<true>(bytes, cs, close, first_bs, out) }
}
#[inline(never)]
pub(crate) unsafe fn unescape_span(
    bytes: &[u8],
    cs: usize,
    close: usize,
    first_bs: usize,
    out: &mut Vec<u8>,
) -> Result<(), JsonParseError> {
    let need = (close - cs) + 32;
    if out.capacity() - out.len() < need {
        out.reserve(need);
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if crate::detect::avx2() {
        return unsafe { unescape_span_avx2(bytes, cs, close, first_bs, out) };
    }
    unsafe { unescape_span_core::<false>(bytes, cs, close, first_bs, out) }
}
#[inline(always)]
pub(crate) fn closing_quote_from_next(
    bytes: &[u8],
    open: usize,
    next_pos: usize,
) -> Result<usize, JsonParseError> {
    let mut k = next_pos;
    if k <= open + 1 || k > bytes.len() {
        return Err(error_at_static(bytes, open, "Unterminated string"));
    }
    if unsafe { *bytes.get_unchecked(k - 1) } == b'"' {
        return Ok(k - 1);
    }
    let ptr = bytes.as_ptr();
    while k >= open + 9 {
        let w = u64::from_le(unsafe { (ptr.add(k - 8) as *const u64).read_unaligned() });
        let xq = w ^ 0x2222_2222_2222_2222;
        let m = xq.wrapping_sub(0x0101_0101_0101_0101) & !xq & 0x8080_8080_8080_8080;
        if m == 0 {
            k -= 8;
            continue;
        }
        let pos = 7 - (m.leading_zeros() >> 3) as usize;
        return Ok(k - 8 + pos);
    }
    while k > open + 1 {
        k -= 1;
        if unsafe { *bytes.get_unchecked(k) } == b'"' {
            return Ok(k);
        }
    }
    Err(error_at_static(bytes, open, "Unterminated string"))
}
#[inline(always)]
pub(crate) fn check_literal_ws(
    bytes: &[u8],
    pos: usize,
    end_bound: usize,
    expected: &[u8],
) -> Result<(), JsonParseError> {
    let p = bytes.as_ptr();
    if expected.len() == 4
        && end_bound >= pos + 4
        && (end_bound == pos + 4 || json_scan::is_whitespace(unsafe { *p.add(pos + 4) }))
        && unsafe { (p.add(pos) as *const [u8; 4]).read_unaligned() == *expected }
    {
        return Ok(());
    }
    if expected.len() == 5
        && end_bound >= pos + 5
        && (end_bound == pos + 5 || json_scan::is_whitespace(unsafe { *p.add(pos + 5) }))
        && unsafe {
            (p.add(pos) as *const [u8; 4]).read_unaligned() == *b"fals" && *p.add(pos + 4) == b'e'
        }
    {
        return Ok(());
    }
    check_literal_slow(bytes, pos, end_bound, expected)
}
#[cold]
#[inline(never)]
fn check_literal_slow(
    bytes: &[u8],
    pos: usize,
    end_bound: usize,
    expected: &[u8],
) -> Result<(), JsonParseError> {
    let n = expected.len();
    if end_bound - pos >= n
        && unsafe { bytes.get_unchecked(pos..pos + n) == expected }
        && (end_bound - pos == n
            || bytes[pos + n..end_bound]
                .iter()
                .all(|&b| json_scan::is_whitespace(b)))
    {
        return Ok(());
    }
    Err(error_at(
        bytes,
        pos,
        format!(
            "Expected '{}'",
            core::str::from_utf8(expected).unwrap_or("?")
        ),
    ))
}
#[cold]
#[inline(never)]
fn unexpected_char_error(bytes: &[u8], pos: usize, b: u8) -> JsonParseError {
    error_at(bytes, pos, format!("Unexpected character '{}'", b as char))
}
pub(crate) const TAG_NULL: u64 = 0;
pub(crate) const TAG_FALSE: u64 = 1;
pub(crate) const TAG_TRUE: u64 = 2;
pub(crate) const TAG_I64_INLINE: u64 = 3;
pub(crate) const TAG_STR_BORROWED: u64 = 4;
pub(crate) const TAG_STR_OWNED: u64 = 5;
pub(crate) const TAG_OBJECT: u64 = 6;
pub(crate) const TAG_ARRAY: u64 = 7;
pub(crate) const TAG_I64_EXT: u64 = 8;
pub(crate) const TAG_U64_EXT: u64 = 9;
pub(crate) const TAG_F64: u64 = 10;
pub(crate) const TAG_STR_BORROWED_LONG: u64 = 11;
pub(crate) const TAG_STR_OWNED_LONG: u64 = 12;
pub(crate) const LEN28_MASK: u64 = (1u64 << 28) - 1;
#[inline(always)]
const fn encode_container_word(tag: u64, end_idx: u32, count: u32) -> u64 {
    (tag << 60) | (((count as u64) & LEN28_MASK) << 32) | (end_idx as u64)
}
#[inline(always)]
unsafe fn write_str_words<const SHORT_DOC: bool>(
    wp: *mut u64,
    tag_short: u64,
    tag_long: u64,
    start: u32,
    len: u32,
) -> *mut u64 {
    unsafe {
        if SHORT_DOC || (len as u64) <= LEN28_MASK {
            wp.write((tag_short << 60) | ((len as u64) << 32) | (start as u64));
            wp.add(1)
        } else {
            wp.write(tag_long << 60);
            wp.add(1).write(((len as u64) << 32) | (start as u64));
            wp.add(2)
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TapeNode {
    Null,
    Bool(bool),
    I64(i64),
    U64(u64),
    F64(f64),
    StrBorrowed { start: u32, len: u32 },
    StrOwned { start: u32, len: u32 },
    Object { end: u32, count: u32 },
    Array { end: u32, count: u32 },
}
#[derive(Clone, Debug)]
pub struct Tape<'a> {
    pub(crate) input: &'a str,
    pub(crate) words: Vec<u64>,
    pub(crate) string_buf: Vec<u8>,
}
impl Default for Tape<'static> {
    fn default() -> Self {
        Self::new()
    }
}
impl<'a> Tape<'a> {
    crate::impl_methods!(
        pub fn new() -> Self => Self::with_capacity(0, 0);
        pub fn len(&self) -> usize => self.words.len();
        pub fn is_empty(&self) -> bool => self.words.is_empty();
        pub fn raw_words(&self) -> &[u64] => &self.words;
        pub fn try_root(&self) -> Option<TapeValue<'_, 'a>> => (!self.words.is_empty()).then_some(TapeValue { tape: self, idx: 0 });
    );
    pub fn with_capacity(words: usize, string_bytes: usize) -> Self {
        Self {
            input: "",
            words: Vec::with_capacity(words),
            string_buf: Vec::with_capacity(string_bytes),
        }
    }
    pub fn clear(&mut self) {
        self.input = "";
        self.words.clear();
        self.string_buf.clear();
    }
    pub fn reset<'b>(mut self) -> Tape<'b> {
        self.clear();
        unsafe { core::mem::transmute::<Tape<'a>, Tape<'b>>(self) }
    }
    pub fn root(&self) -> TapeValue<'_, 'a> {
        assert!(!self.words.is_empty(), "Tape is empty");
        TapeValue { tape: self, idx: 0 }
    }
    /// Serialize the root value into a new JSON `String`, using [`crate::pool::global_pool`] when large.
    pub fn to_json_string_par(&self) -> String {
        if self.words.is_empty() {
            return String::new();
        }
        let root = self.root();
        let top_len = root.len();
        let threads = crate::pool::effective_threads();
        if threads <= 1 || top_len < 64 || self.input.len() < 262_144 {
            return root.to_json_string();
        }
        let w = self.words[0];
        let tag = w >> 60;
        let end = (w as u32) as usize;
        if tag != TAG_ARRAY && tag != TAG_OBJECT {
            return root.to_json_string();
        }
        let mut items: Vec<(usize, usize)> = Vec::with_capacity(top_len);
        let mut cur = 1usize;
        while cur < end {
            if tag == TAG_ARRAY {
                let nxt = self.next_idx_at(cur);
                items.push((cur, usize::MAX));
                cur = nxt;
            } else {
                let Some((_, vi)) = self.resolve_str_at(cur) else {
                    break;
                };
                let nxt = self.next_idx_at(vi);
                items.push((cur, vi));
                cur = nxt;
            }
        }
        if items.len() < 64 {
            return root.to_json_string();
        }
        let n_chunks = (threads * 2).min(items.len() / 16).max(2);
        let step = items.len().div_ceil(n_chunks);
        let chunks = crate::pool::global_pool().par_map_indexed(
            items.len().div_ceil(step),
            2,
            &|cidx, _: &mut ()| {
                let s = cidx * step;
                let e = (s + step).min(items.len());
                let mut part = Vec::with_capacity((e - s) * 24);
                crate::serialize::serialize_tape_chunk_into(
                    self,
                    &items[s..e],
                    tag == TAG_OBJECT,
                    s == 0,
                    e == items.len(),
                    &mut part,
                );
                part
            },
        );
        crate::index_parser::par_join_json(chunks)
    }
    #[inline(always)]
    fn unpack_str_span(&self, idx: usize, w: u64, is_long: bool) -> (u32, u32) {
        if is_long {
            let w2 = self.words[idx + 1];
            (w2 as u32, (w2 >> 32) as u32)
        } else {
            (w as u32, ((w >> 32) & LEN28_MASK) as u32)
        }
    }
    #[inline(always)]
    fn decode_node(&self, idx: usize) -> TapeNode {
        let w = self.words[idx];
        let (hi, lo, tag) = (((w >> 32) & LEN28_MASK) as u32, w as u32, w >> 60);
        if tag < TAG_I64_EXT {
            return match tag {
                TAG_FALSE => TapeNode::Bool(false),
                TAG_TRUE => TapeNode::Bool(true),
                TAG_I64_INLINE => TapeNode::I64(((w as i64) << 4) >> 4),
                TAG_STR_BORROWED => TapeNode::StrBorrowed { start: lo, len: hi },
                TAG_STR_OWNED => TapeNode::StrOwned { start: lo, len: hi },
                TAG_OBJECT => TapeNode::Object { end: lo, count: hi },
                TAG_ARRAY => TapeNode::Array { end: lo, count: hi },
                _ => TapeNode::Null,
            };
        }
        let w2 = self.words[idx + 1];
        match tag {
            TAG_I64_EXT => TapeNode::I64(w2 as i64),
            TAG_U64_EXT => TapeNode::U64(w2),
            TAG_F64 => TapeNode::F64(f64::from_bits(w2)),
            TAG_STR_BORROWED_LONG => TapeNode::StrBorrowed {
                start: w2 as u32,
                len: (w2 >> 32) as u32,
            },
            TAG_STR_OWNED_LONG => TapeNode::StrOwned {
                start: w2 as u32,
                len: (w2 >> 32) as u32,
            },
            _ => TapeNode::Null,
        }
    }
    #[inline(always)]
    fn next_idx_at(&self, idx: usize) -> usize {
        unsafe { self.next_idx_at_unchecked(idx) }
    }
    #[inline(always)]
    pub(crate) unsafe fn next_idx_at_unchecked(&self, idx: usize) -> usize {
        let w = unsafe { *self.words.get_unchecked(idx) };
        if (w >> 61) == 3 {
            (w as u32) as usize
        } else {
            idx + 1 + ((w >> 63) as usize)
        }
    }
    #[inline(always)]
    pub(crate) fn resolve_str_at(&self, idx: usize) -> Option<(&str, usize)> {
        let w = self.words[idx];
        let (borrowed, is_long) = match w >> 60 {
            TAG_STR_BORROWED => (true, false),
            TAG_STR_OWNED => (false, false),
            TAG_STR_BORROWED_LONG => (true, true),
            TAG_STR_OWNED_LONG => (false, true),
            _ => return None,
        };
        let (s, n) = self.unpack_str_span(idx, w, is_long);
        let buf = if borrowed {
            self.input.as_bytes()
        } else {
            &self.string_buf[..]
        };
        Some((
            unsafe { str::from_utf8_unchecked(&buf[s as usize..s as usize + n as usize]) },
            idx + 1 + usize::from(is_long),
        ))
    }
}
#[derive(Clone, Copy)]
pub struct TapeValue<'t, 'a> {
    pub(crate) tape: &'t Tape<'a>,
    pub(crate) idx: usize,
}
macro_rules! tape_is_fn {
    ($($fn_name:ident => $($tag:ident)|+),* $(,)?) => {$(
        #[inline(always)] pub fn $fn_name(&self) -> bool { matches!(self.tape.words[self.idx] >> 60, $($tag)|+) }
    )*};
}
impl<'t, 'a> TapeValue<'t, 'a> {
    crate::impl_methods!(
        #[inline(always)] pub fn node(&self) -> TapeNode => self.tape.decode_node(self.idx);
        #[inline(always)] pub fn next_idx(&self) -> usize => self.tape.next_idx_at(self.idx);
        #[inline(always)] pub fn as_str(&self) -> Option<&'t str> => self.tape.resolve_str_at(self.idx).map(|(s, _)| s);
        #[inline(always)] pub fn is_empty(&self) -> bool => self.len() == 0;
        pub fn get(&self, key: &str) -> Option<TapeValue<'t, 'a>> => self.find_key::<false>(key);
        pub fn get_first(&self, key: &str) -> Option<TapeValue<'t, 'a>> => self.find_key::<true>(key);
        pub fn to_json_string(&self) -> String => crate::serialize::serialize_tape_string(self.tape, self.idx);
        pub fn to_json_into(&self, out: &mut Vec<u8>) => crate::serialize::serialize_tape_into(self.tape, self.idx, out);
    );
    tape_is_fn!(
        is_null => TAG_NULL, is_bool => TAG_FALSE | TAG_TRUE,
        is_number => TAG_I64_INLINE | TAG_I64_EXT | TAG_U64_EXT | TAG_F64,
        is_string => TAG_STR_BORROWED | TAG_STR_OWNED | TAG_STR_BORROWED_LONG | TAG_STR_OWNED_LONG,
        is_array => TAG_ARRAY, is_object => TAG_OBJECT,
    );
    #[inline(always)]
    pub fn as_bool(&self) -> Option<bool> {
        match self.tape.words[self.idx] >> 60 {
            TAG_FALSE => Some(false),
            TAG_TRUE => Some(true),
            _ => None,
        }
    }
    #[inline(always)]
    pub fn as_number(&self) -> Option<Number> {
        let w = self.tape.words[self.idx];
        match w >> 60 {
            TAG_I64_INLINE => Some(Number::I64(((w as i64) << 4) >> 4)),
            TAG_I64_EXT => Some(Number::I64(self.tape.words[self.idx + 1] as i64)),
            TAG_U64_EXT => Some(Number::U64(self.tape.words[self.idx + 1])),
            TAG_F64 => Some(Number::F64(f64::from_bits(self.tape.words[self.idx + 1]))),
            _ => None,
        }
    }
    crate::impl_num_accessors!(self, as_number);
    #[inline(always)]
    pub fn len(&self) -> usize {
        let w = self.tape.words[self.idx];
        if matches!(w >> 60, TAG_OBJECT | TAG_ARRAY) {
            ((w >> 32) & LEN28_MASK) as usize
        } else {
            0
        }
    }
    fn find_key<const FIRST: bool>(&self, key: &str) -> Option<TapeValue<'t, 'a>> {
        let w = self.tape.words[self.idx];
        if (w >> 60) != TAG_OBJECT {
            return None;
        }
        let (end, words, input_bytes, target) = (
            (w & 0xFFFF_FFFF) as usize,
            self.tape.words.as_slice(),
            self.tape.input.as_bytes(),
            key.as_bytes(),
        );
        let expected_hi = if target.len() <= LEN28_MASK as usize {
            (TAG_STR_BORROWED << 28) | (target.len() as u64)
        } else {
            u64::MAX
        };
        let (mut cur, mut found) = (self.idx + 1, None);
        while cur < end {
            let kw = unsafe { *words.get_unchecked(cur) };
            let hi = kw >> 32;
            let (matched, val_idx) = if hi == expected_hi {
                let (s, tlen) = ((kw as u32) as usize, target.len());
                let eq = unsafe { input_bytes.get_unchecked(s..s + tlen) == target };
                (eq, cur + 1)
            } else if (hi >> 28) == TAG_STR_BORROWED {
                (false, cur + 1)
            } else {
                let (k, vi) = self.tape.resolve_str_at(cur)?;
                (k == key, vi)
            };
            if matched {
                if FIRST {
                    return Some(TapeValue {
                        tape: self.tape,
                        idx: val_idx,
                    });
                }
                found = Some(val_idx);
            }
            cur = unsafe { self.tape.next_idx_at_unchecked(val_idx) };
        }
        found.map(|idx| TapeValue {
            tape: self.tape,
            idx,
        })
    }
    pub fn get_index(&self, index: usize) -> Option<TapeValue<'t, 'a>> {
        let w = self.tape.words[self.idx];
        if (w >> 60) != TAG_ARRAY || index >= ((w >> 32) & LEN28_MASK) as usize {
            return None;
        }
        let (mut cur, mut rem) = (self.idx + 1, index);
        while rem > 0 {
            cur = unsafe { self.tape.next_idx_at_unchecked(cur) };
            rem -= 1;
        }
        Some(TapeValue {
            tape: self.tape,
            idx: cur,
        })
    }
    fn container_range(&self, tag: u64) -> (usize, usize) {
        let w = self.tape.words[self.idx];
        if (w >> 60) == tag {
            (self.idx + 1, (w & 0xFFFF_FFFF) as usize)
        } else {
            (0, 0)
        }
    }
    pub fn array_iter(&self) -> TapeArrayIter<'t, 'a> {
        let (cur, end) = self.container_range(TAG_ARRAY);
        TapeArrayIter {
            tape: self.tape,
            cur,
            end,
        }
    }
    pub fn object_iter(&self) -> TapeObjectIter<'t, 'a> {
        let (cur, end) = self.container_range(TAG_OBJECT);
        TapeObjectIter {
            tape: self.tape,
            cur,
            end,
        }
    }
}
impl fmt::Display for TapeValue<'_, '_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_json_string())
    }
}
impl fmt::Display for Tape<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.words.is_empty() {
            Ok(())
        } else {
            f.write_str(&self.root().to_json_string())
        }
    }
}
pub struct TapeArrayIter<'t, 'a> {
    tape: &'t Tape<'a>,
    cur: usize,
    end: usize,
}
impl<'t, 'a> Iterator for TapeArrayIter<'t, 'a> {
    type Item = TapeValue<'t, 'a>;
    #[inline(always)]
    fn next(&mut self) -> Option<Self::Item> {
        if self.cur >= self.end {
            return None;
        }
        let v = TapeValue {
            tape: self.tape,
            idx: self.cur,
        };
        self.cur = self.tape.next_idx_at(self.cur);
        Some(v)
    }
}
pub struct TapeObjectIter<'t, 'a> {
    tape: &'t Tape<'a>,
    cur: usize,
    end: usize,
}
impl<'t, 'a> Iterator for TapeObjectIter<'t, 'a> {
    type Item = (&'t str, TapeValue<'t, 'a>);
    #[inline(always)]
    fn next(&mut self) -> Option<Self::Item> {
        if self.cur >= self.end {
            return None;
        }
        let (key, val_idx) = self.tape.resolve_str_at(self.cur)?;
        self.cur = self.tape.next_idx_at(val_idx);
        Some((
            key,
            TapeValue {
                tape: self.tape,
                idx: val_idx,
            },
        ))
    }
}
pub fn parse_tape<'a>(input: &'a str) -> Result<Tape<'a>, JsonParseError> {
    let mut tape = Tape::with_capacity(input.len() / 6, 0);
    crate::pool::with_tls_scratch(|scratch| parse_tape_into(input, scratch, &mut tape))?;
    Ok(tape)
}
/// Validate UTF-8 if needed (`!TRUST_UTF8` via `index.has_non_ascii`) and parse raw JSON `bytes` into `tape`.
pub fn parse_tape_bytes_into<'a>(
    bytes: &'a [u8],
    scratch: &mut ParserScratch,
    tape: &mut Tape<'a>,
) -> Result<(), JsonParseError> {
    stage1_scan_bytes(bytes, scratch)?;
    let s = scratch.index.ensure_utf8_valid(bytes)?;
    parse_tape_pre_scanned::<false>(bytes, s, scratch, tape)
}
#[inline(always)]
fn finish_single_check(
    bytes: &[u8],
    tok_ptr: *const u32,
    tok_end: *const u32,
) -> Result<(), JsonParseError> {
    if tok_ptr < tok_end {
        return Err(error_at_static(
            bytes,
            unsafe { *tok_ptr as usize },
            "Unexpected content after JSON value",
        ));
    }
    Ok(())
}
#[inline(always)]
unsafe fn run_tape_loop<
    'a,
    const CLEAN: bool,
    const HAS_CTRL: bool,
    const SHORT_DOC: bool,
    const SINGLE: bool,
    F: FnMut(&Tape<'a>),
>(
    bytes: &[u8],
    index: &CompactIndex,
    tape: &mut Tape<'a>,
    tok_ptr: &mut *const u32,
    on_doc: &mut F,
) -> Result<(), JsonParseError> {
    let tok_end = unsafe { index.tokens.as_ptr().add(index.tokens.len()) };
    if SINGLE {
        unsafe {
            parse_tape_core::<CLEAN, HAS_CTRL, SHORT_DOC>(bytes, index, tape, tok_ptr)?;
        }
        return finish_single_check(bytes, *tok_ptr, tok_end);
    }
    while *tok_ptr < tok_end {
        if !CLEAN && !tape.string_buf.is_empty() {
            tape.string_buf.clear();
        }
        if let Err(e) =
            unsafe { parse_tape_core::<CLEAN, HAS_CTRL, SHORT_DOC>(bytes, index, tape, tok_ptr) }
        {
            tape.words.clear();
            return Err(e);
        }
        on_doc(tape);
    }
    Ok(())
}
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn run_tape_cold<'a, const SINGLE: bool, F: FnMut(&Tape<'a>)>(
    bytes: &[u8],
    index: &CompactIndex,
    tape: &mut Tape<'a>,
    tok_ptr: &mut *const u32,
    on_doc: &mut F,
) -> Result<(), JsonParseError> {
    macro_rules! go {
        ($c:expr, $h:expr, $s:expr) => {
            unsafe { run_tape_loop::<$c, $h, $s, SINGLE, F>(bytes, index, tape, tok_ptr, on_doc) }
        };
    }
    match (
        !index.has_backslash,
        index.has_ctrl_error,
        bytes.len() <= LEN28_MASK as usize,
    ) {
        (true, true, true) => go!(true, true, true),
        (true, true, false) => go!(true, true, false),
        (true, false, false) => go!(true, false, false),
        (false, true, true) => go!(false, true, true),
        (false, true, false) => go!(false, true, false),
        (false, false, false) => go!(false, false, false),
        _ => go!(false, false, true),
    }
}
#[inline(always)]
fn dispatch_tape<'a, const SINGLE: bool, F: FnMut(&Tape<'a>)>(
    bytes: &[u8],
    index: &CompactIndex,
    tape: &mut Tape<'a>,
    tok_ptr: &mut *const u32,
    on_doc: &mut F,
) -> Result<(), JsonParseError> {
    if !index.has_ctrl_error && bytes.len() <= LEN28_MASK as usize {
        #[cfg(target_arch = "x86_64")]
        if crate::detect::bmi2_popcnt() {
            #[target_feature(enable = "bmi1,bmi2,lzcnt,popcnt")]
            unsafe fn run_bmi2<'a, const CLEAN: bool, const SINGLE: bool, F: FnMut(&Tape<'a>)>(
                bytes: &[u8],
                index: &CompactIndex,
                tape: &mut Tape<'a>,
                tok_ptr: &mut *const u32,
                on_doc: &mut F,
            ) -> Result<(), JsonParseError> {
                unsafe {
                    run_tape_loop::<CLEAN, false, true, SINGLE, F>(
                        bytes, index, tape, tok_ptr, on_doc,
                    )
                }
            }
            return if !index.has_backslash {
                unsafe { run_bmi2::<true, SINGLE, F>(bytes, index, tape, tok_ptr, on_doc) }
            } else {
                unsafe { run_bmi2::<false, SINGLE, F>(bytes, index, tape, tok_ptr, on_doc) }
            };
        }
        return if !index.has_backslash {
            unsafe {
                run_tape_loop::<true, false, true, SINGLE, F>(bytes, index, tape, tok_ptr, on_doc)
            }
        } else {
            unsafe {
                run_tape_loop::<false, false, true, SINGLE, F>(bytes, index, tape, tok_ptr, on_doc)
            }
        };
    }
    unsafe { run_tape_cold::<SINGLE, F>(bytes, index, tape, tok_ptr, on_doc) }
}
pub fn parse_tape_into<'a>(
    input: &'a str,
    scratch: &mut ParserScratch,
    tape: &mut Tape<'a>,
) -> Result<(), JsonParseError> {
    let bytes = stage1_scan_tokens(input, scratch)?;
    parse_tape_pre_scanned::<true>(bytes, input, scratch, tape)
}
#[inline(always)]
fn parse_tape_pre_scanned<'a, const _TRUST_UTF8: bool>(
    bytes: &'a [u8],
    input: &'a str,
    scratch: &mut ParserScratch,
    tape: &mut Tape<'a>,
) -> Result<(), JsonParseError> {
    tape.clear();
    tape.input = input;
    tape.words
        .reserve(scratch.index.tokens.len().saturating_add(32));
    let mut tok_ptr = scratch.index.tokens.as_ptr();
    let mut noop = |_: &Tape<'a>| {};
    let res = dispatch_tape::<true, _>(bytes, &scratch.index, tape, &mut tok_ptr, &mut noop);
    if res.is_err() {
        tape.words.clear();
    }
    res
}
#[inline(always)]
pub(crate) fn for_each_ndjson_window_bytes<'a>(
    bytes: &'a [u8],
    window_bytes: usize,
    mut f: impl FnMut(&'a [u8]) -> Result<bool, JsonParseError>,
) -> Result<(), JsonParseError> {
    let mut off = 0usize;
    while off < bytes.len() {
        let win_start = off;
        let approx_end = (off + window_bytes).min(bytes.len());
        let win_end = if approx_end < bytes.len() {
            crate::byte_scan::memchr_newline(&bytes[approx_end..])
                .map_or(bytes.len(), |nl| approx_end + nl + 1)
        } else {
            bytes.len()
        };
        let window = &bytes[win_start..win_end];
        off = win_end;
        match f(window) {
            Ok(true) => {}
            Ok(false) => return Ok(()),
            Err(e) => {
                return Err(if win_start > 0 {
                    crate::index_parser::adjust_window_parse_error(e, &bytes[..win_start])
                } else {
                    e
                });
            }
        }
    }
    Ok(())
}
#[inline(always)]
fn run_ndjson_tape_window<'a, const CHECK_UTF8: bool, F: FnMut(&Tape<'a>)>(
    win_bytes: &'a [u8],
    scratch: &mut ParserScratch,
    tape: &mut Tape<'a>,
    on_doc: &mut F,
) -> Result<bool, JsonParseError> {
    crate::index_parser::check_doc_bytes(win_bytes)?;
    let window = if CHECK_UTF8 {
        json_scan::scan_tokens_only_bytes_into(win_bytes, &mut scratch.index);
        if scratch.index.end_in_string {
            return Err(crate::index_parser::unterminated_string_error(
                win_bytes,
                &scratch.index,
            ));
        }
        scratch.index.ensure_utf8_valid(win_bytes)?
    } else {
        json_scan::scan_tokens_only_into(win_bytes, &mut scratch.index);
        if scratch.index.end_in_string {
            return Err(crate::index_parser::unterminated_string_error(
                win_bytes,
                &scratch.index,
            ));
        }
        // SAFETY: caller passed pre-validated `&str` split at ASCII newlines.
        unsafe { core::str::from_utf8_unchecked(win_bytes) }
    };
    if scratch.index.tokens.is_empty() {
        return Ok(true);
    }
    tape.input = window;
    tape.words
        .reserve(scratch.index.tokens.len().saturating_add(32));
    let mut tok_ptr = scratch.index.tokens.as_ptr();
    dispatch_tape::<false, F>(win_bytes, &scratch.index, tape, &mut tok_ptr, on_doc)?;
    Ok(true)
}
/// Stream all NDJSON documents in `input` using batched Stage-1 SIMD scanning per ~64 KiB window.
pub fn for_each_ndjson_tape_batch<'a, F: FnMut(&Tape<'a>)>(
    input: &'a str,
    scratch: &mut ParserScratch,
    tape: &mut Tape<'a>,
    mut on_doc: F,
) -> Result<(), JsonParseError> {
    for_each_ndjson_window_bytes(input.as_bytes(), 64 * 1024, |win_bytes| {
        run_ndjson_tape_window::<false, F>(win_bytes, scratch, tape, &mut on_doc)
    })
}
/// Stream all NDJSON documents in raw UTF-8 `bytes` with fused Stage-1 SIMD UTF-8 validation per
/// ~64 KiB window, avoiding a separate whole-buffer UTF-8 pre-pass.
pub fn for_each_ndjson_tape_batch_bytes<'a, F: FnMut(&Tape<'a>)>(
    bytes: &'a [u8],
    scratch: &mut ParserScratch,
    tape: &mut Tape<'a>,
    mut on_doc: F,
) -> Result<(), JsonParseError> {
    for_each_ndjson_window_bytes(bytes, 64 * 1024, |win_bytes| {
        run_ndjson_tape_window::<true, F>(win_bytes, scratch, tape, &mut on_doc)
    })
}
/// Process NDJSON lines in `input` across parallel newline-aligned chunks using [`crate::pool::global_pool`].
pub fn for_each_ndjson_tape_batch_par<F>(input: &str, f: F) -> Result<(), JsonParseError>
where
    F: Fn(usize, &Tape<'_>) + Sync,
{
    let bytes = input.as_bytes();
    if bytes.is_empty() {
        return Ok(());
    }
    let Some(chunks) = crate::index_parser::par_ndjson_chunks(input, 65_536) else {
        let (mut scratch, mut tape) = (ParserScratch::new(), Tape::new());
        return for_each_ndjson_tape_batch(input, &mut scratch, &mut tape, |t| f(0, t));
    };
    let results =
        crate::pool::global_pool().par_map_indexed(chunks.len(), 2, &|cidx,
                                                                      (scratch, tape): &mut (
            ParserScratch,
            Tape<'static>,
        )|
         -> Result<
            (),
            JsonParseError,
        > {
            let chunk = chunks[cidx];
            // SAFETY: callback sees synchronous borrows bounded to this task; `tape` is reset afterwards.
            let mut local_tape = core::mem::take(tape).reset();
            let res = for_each_ndjson_tape_batch(chunk, scratch, &mut local_tape, |t| f(cidx, t));
            *tape = local_tape.reset();
            res
        });
    for r in results {
        r?;
    }
    Ok(())
}
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn write_str_span<const CLEAN: bool, const HAS_CTRL: bool, const SHORT_DOC: bool>(
    bytes: &[u8],
    open: usize,
    close: usize,
    wp: *mut u64,
    string_buf: &mut Vec<u8>,
    bs_block_bits: &[u64],
) -> Result<*mut u64, JsonParseError> {
    let cs = open + 1;
    if HAS_CTRL && let Some(rel) = find_ctrl_swar(&bytes[cs..close]) {
        return Err(error_at_static(
            bytes,
            cs + rel,
            "Unescaped control character in string",
        ));
    }
    if !CLEAN
        && json_scan::span_may_have_backslash(bs_block_bits, cs, close)
        && let Some(first_rel) = find_backslash_swar(unsafe { bytes.get_unchecked(cs..close) })
    {
        let start = string_buf.len() as u32;
        unsafe { unescape_span(bytes, cs, close, cs + first_rel, string_buf)? };
        let len = (string_buf.len() as u32) - start;
        return Ok(unsafe {
            write_str_words::<SHORT_DOC>(wp, TAG_STR_OWNED, TAG_STR_OWNED_LONG, start, len)
        });
    }
    Ok(unsafe {
        write_str_words::<SHORT_DOC>(
            wp,
            TAG_STR_BORROWED,
            TAG_STR_BORROWED_LONG,
            cs as u32,
            (close - cs) as u32,
        )
    })
}
#[inline(always)]
unsafe fn finish_tape_words(
    tok_ptr: *const u32,
    tok_out: &mut *const u32,
    wp: *mut u64,
    words_base: *mut u64,
    words: &mut Vec<u64>,
) {
    *tok_out = tok_ptr;
    unsafe { words.set_len(wp.offset_from(words_base) as usize) };
}
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn parse_tape_primitive<
    const CLEAN: bool,
    const HAS_CTRL: bool,
    const SHORT_DOC: bool,
    const ALLOW_NUM: bool,
>(
    b: u8,
    pos: usize,
    bytes: &[u8],
    tok_ptr: &mut *const u32,
    wp: &mut *mut u64,
    string_buf: &mut Vec<u8>,
    bs_block_bits: &[u64],
) -> Result<(), JsonParseError> {
    let next_tok = unsafe {
        *tok_ptr = (*tok_ptr).add(1);
        *(*tok_ptr) as usize
    };
    if b == b'"' {
        let close = closing_quote_from_next(bytes, pos, next_tok)?;
        *wp = unsafe {
            write_str_span::<CLEAN, HAS_CTRL, SHORT_DOC>(
                bytes,
                pos,
                close,
                *wp,
                string_buf,
                bs_block_bits,
            )?
        };
    } else if ALLOW_NUM && ((b.wrapping_sub(b'0') <= 9) | (b == b'-')) {
        *wp = if next_tok <= bytes.len().saturating_sub(24) {
            unsafe { parse_number_into_tape_fast(bytes, pos, *wp) }
        } else {
            unsafe { parse_number_into_tape_cold(bytes, pos, *wp) }
        }
        .map_err(|e| error_at_static(bytes, pos, e))?;
    } else {
        let (lit, tag) = match b {
            b't' => (&b"true"[..], TAG_TRUE),
            b'n' => (&b"null"[..], TAG_NULL),
            b'f' => (&b"false"[..], TAG_FALSE),
            _ => return Err(unexpected_char_error(bytes, pos, b)),
        };
        check_literal_ws(bytes, pos, next_tok, lit)?;
        unsafe {
            (*wp).write(tag << 60);
            *wp = (*wp).add(1);
        }
    }
    Ok(())
}
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn parse_root_primitive<const CLEAN: bool, const HAS_CTRL: bool, const SHORT_DOC: bool>(
    root_b: u8,
    root_pos: usize,
    bytes: &[u8],
    mut tok_ptr: *const u32,
    tok_out: &mut *const u32,
    mut wp: *mut u64,
    words_base: *mut u64,
    tape: &mut Tape<'_>,
    bs_block_bits: &[u64],
) -> Result<(), JsonParseError> {
    unsafe {
        parse_tape_primitive::<CLEAN, HAS_CTRL, SHORT_DOC, true>(
            root_b,
            root_pos,
            bytes,
            &mut tok_ptr,
            &mut wp,
            &mut tape.string_buf,
            bs_block_bits,
        )?;
        finish_tape_words(tok_ptr, tok_out, wp, words_base, &mut tape.words);
    }
    Ok(())
}
#[inline(always)]
unsafe fn parse_tape_core<const CLEAN: bool, const HAS_CTRL: bool, const SHORT_DOC: bool>(
    bytes: &[u8],
    index: &CompactIndex,
    tape: &mut Tape<'_>,
    tok_out: &mut *const u32,
) -> Result<(), JsonParseError> {
    let (tokens, bytes_len, mut tok_ptr, bytes_ptr, words_base) = (
        index.tokens.as_slice(),
        bytes.len(),
        *tok_out,
        bytes.as_ptr(),
        tape.words.as_mut_ptr(),
    );
    let (tok_end, mut wp) = (unsafe { tokens.as_ptr().add(tokens.len()) }, words_base);
    let safe_end = bytes_len.saturating_sub(24);
    let bs_block_bits = index.bs_block_bits.as_slice();
    let (root_pos, root_b) = (unsafe { *tok_ptr as usize }, unsafe {
        *bytes_ptr.add(*tok_ptr as usize)
    });
    if root_b != b'{' && root_b != b'[' {
        return unsafe {
            parse_root_primitive::<CLEAN, HAS_CTRL, SHORT_DOC>(
                root_b,
                root_pos,
                bytes,
                tok_ptr,
                tok_out,
                wp,
                words_base,
                tape,
                bs_block_bits,
            )
        };
    }
    let (mut cur_node_idx, mut cur_count, mut depth) = (0u32, 0u32, 1usize);
    let (close0, tag0) = if root_b == b'{' {
        (b'}', TAG_OBJECT)
    } else {
        (b']', TAG_ARRAY)
    };
    tok_ptr = unsafe { tok_ptr.add(1) };
    if tok_ptr < tok_end && unsafe { *bytes_ptr.add(*tok_ptr as usize) } == close0 {
        tok_ptr = unsafe { tok_ptr.add(1) };
        unsafe {
            wp.write(encode_container_word(tag0, 1, 0));
            finish_tape_words(tok_ptr, tok_out, wp.add(1), words_base, &mut tape.words);
        }
        return Ok(());
    }
    wp = unsafe { wp.add(1) };
    let mut state_obj = root_b == b'{';
    let mut stack = [MaybeUninit::<u64>::uninit(); MAX_DEPTH];
    macro_rules! close_cur_container {
        ($tag:expr, $sep_pos:expr, $limit_msg:expr) => {{
            if cur_count > LEN28_MASK as u32 {
                return Err(error_at_static(bytes, $sep_pos, $limit_msg));
            }
            tok_ptr = unsafe { tok_ptr.add(1) };
            unsafe {
                words_base
                    .add(cur_node_idx as usize)
                    .write(encode_container_word(
                        $tag,
                        wp.offset_from(words_base) as u32,
                        cur_count,
                    ));
            }
        }};
    }
    macro_rules! sep_or_close {
        ($is_obj:expr) => {{
            let (close_ch, tag, unterm, limit_msg, exp_msg) = if $is_obj {
                (
                    b'}',
                    TAG_OBJECT,
                    "Unterminated object",
                    "Object exceeds maximum 2^28 entries",
                    "Expected ',' or '}'",
                )
            } else {
                (
                    b']',
                    TAG_ARRAY,
                    "Unterminated array",
                    "Array exceeds maximum 2^28 elements",
                    "Expected ',' or ']'",
                )
            };
            if tok_ptr >= tok_end {
                return Err(error_at_static(bytes, bytes_len, unterm));
            }
            let sep_pos = unsafe { *tok_ptr as usize };
            let sep = unsafe { *bytes_ptr.add(sep_pos) };
            if sep == b',' {
                tok_ptr = unsafe { tok_ptr.add(1) };
                true
            } else if sep == close_ch {
                close_cur_container!(tag, sep_pos, limit_msg);
                false
            } else {
                return Err(error_at_static(bytes, sep_pos, exp_msg));
            }
        }};
    }
    macro_rules! close_and_unwind {
        ($cur_is_obj:expr, $outer:lifetime) => {{
            loop {
                depth -= 1;
                if depth == 0 {
                    break $outer;
                }
                let packed = unsafe { stack.get_unchecked(depth - 1).assume_init() };
                let p_obj = (packed as i64) < 0;
                (cur_node_idx, cur_count) =
                    (packed as u32, (((packed >> 32) as u32) & 0x7FFF_FFFF) + 1);
                if sep_or_close!(p_obj) {
                    if p_obj == $cur_is_obj {
                        break;
                    }
                    state_obj = p_obj;
                    continue $outer;
                }
            }
        }};
    }
    macro_rules! mode_loop {
        ($is_obj:expr, $outer:lifetime) => {
            'elem: loop {
                if $is_obj {
                    if tok_ptr >= tok_end {
                        return Err(error_at_static(bytes, bytes_len, "Unterminated object"));
                    }
                    let key_pos = unsafe { *tok_ptr as usize };
                    if unsafe { *bytes_ptr.add(key_pos) } != b'"' {
                        return Err(error_at_static(bytes, key_pos, "Expected '\"'"));
                    }
                    let colon_pos = unsafe {
                        tok_ptr = tok_ptr.add(1);
                        *tok_ptr as usize
                    };
                    let close = closing_quote_from_next(bytes, key_pos, colon_pos)?;
                    wp = unsafe {
                        write_str_span::<CLEAN, HAS_CTRL, SHORT_DOC>(
                            bytes,
                            key_pos,
                            close,
                            wp,
                            &mut tape.string_buf,
                            bs_block_bits,
                        )?
                    };
                    if tok_ptr >= tok_end {
                        return Err(error_at_static(bytes, bytes_len, "Unterminated object"));
                    }
                    if unsafe { *bytes_ptr.add(colon_pos) } != b':' {
                        return Err(error_at_static(bytes, colon_pos, "Expected ',' or '}'"));
                    }
                    tok_ptr = unsafe { tok_ptr.add(1) };
                }
                if tok_ptr >= tok_end {
                    return Err(error_at_static(bytes, bytes_len, "Unexpected end of input"));
                }
                let (pos, b) = unsafe {
                    let p = *tok_ptr as usize;
                    (p, *bytes_ptr.add(p))
                };
                if !$is_obj && ((b.wrapping_sub(b'0') <= 9) | (b == b'-')) {
                    let mut np = pos;
                    let safe_tok_end = if tokens.len() >= 4 {
                        unsafe { tok_end.sub(4) }
                    } else {
                        tokens.as_ptr()
                    };
                    loop {
                        if tok_ptr < safe_tok_end {
                            let (next_tok, after_sep_tok) = unsafe {
                                let pair =
                                    u64::from_le((tok_ptr.add(1) as *const u64).read_unaligned());
                                ((pair as u32) as usize, (pair >> 32) as usize)
                            };
                            tok_ptr = unsafe { tok_ptr.add(1) };
                            let sep = unsafe { *bytes_ptr.add(next_tok) };
                            wp = if next_tok <= safe_end {
                                unsafe { parse_number_into_tape_fast(bytes, np, wp) }
                            } else {
                                unsafe { parse_number_into_tape_cold(bytes, np, wp) }
                            }
                            .map_err(|e| error_at_static(bytes, np, e))?;
                            cur_count += 1;
                            if sep == b',' {
                                tok_ptr = unsafe { tok_ptr.add(1) };
                                np = after_sep_tok;
                                let nb = unsafe { *bytes_ptr.add(np) };
                                if (nb.wrapping_sub(b'0') <= 9) | (nb == b'-') {
                                    continue;
                                }
                                continue 'elem;
                            } else if sep == b']' {
                                close_cur_container!(
                                    TAG_ARRAY,
                                    next_tok,
                                    "Array exceeds maximum 2^28 elements"
                                );
                                close_and_unwind!(false, $outer);
                                continue 'elem;
                            } else {
                                return Err(error_at_static(
                                    bytes,
                                    next_tok,
                                    "Expected ',' or ']'",
                                ));
                            }
                        }
                        if unsafe { tok_ptr.add(1) } >= tok_end {
                            return Err(error_at_static(bytes, bytes_len, "Unterminated array"));
                        }
                        let next_tok = unsafe {
                            tok_ptr = tok_ptr.add(1);
                            *tok_ptr as usize
                        };
                        wp = if next_tok <= safe_end {
                            unsafe { parse_number_into_tape_fast(bytes, np, wp) }
                        } else {
                            unsafe { parse_number_into_tape_cold(bytes, np, wp) }
                        }
                        .map_err(|e| error_at_static(bytes, np, e))?;
                        cur_count += 1;
                        let sep = unsafe { *bytes_ptr.add(next_tok) };
                        if sep == b',' {
                            tok_ptr = unsafe { tok_ptr.add(1) };
                            if tok_ptr >= tok_end {
                                return Err(error_at_static(
                                    bytes,
                                    bytes_len,
                                    "Unexpected end of input",
                                ));
                            }
                            np = unsafe { *tok_ptr as usize };
                            let nb = unsafe { *bytes_ptr.add(np) };
                            if (nb.wrapping_sub(b'0') <= 9) | (nb == b'-') {
                                continue;
                            }
                            continue 'elem;
                        } else if sep == b']' {
                            close_cur_container!(
                                TAG_ARRAY,
                                next_tok,
                                "Array exceeds maximum 2^28 elements"
                            );
                            close_and_unwind!(false, $outer);
                            continue 'elem;
                        } else {
                            return Err(error_at_static(
                                bytes,
                                next_tok,
                                "Expected ',' or ']'",
                            ));
                        }
                    }
                }
                if b == b'{' || b == b'[' {
                    let child_obj = b == b'{';
                    let (close_c, tag_c) = if child_obj {
                        (b'}', TAG_OBJECT)
                    } else {
                        (b']', TAG_ARRAY)
                    };
                    tok_ptr = unsafe { tok_ptr.add(1) };
                    if depth >= MAX_DEPTH {
                        return Err(error_at_static(bytes, pos, "Nesting too deep"));
                    }
                    if tok_ptr < tok_end && unsafe { *bytes_ptr.add(*tok_ptr as usize) } == close_c
                    {
                        tok_ptr = unsafe { tok_ptr.add(1) };
                        unsafe {
                            let idx = wp.offset_from(words_base) as u32 + 1;
                            wp.write(encode_container_word(tag_c, idx, 0));
                            wp = wp.add(1);
                        }
                    } else {
                        unsafe {
                            stack.get_unchecked_mut(depth - 1).write(
                                (($is_obj as u64) << 63)
                                    | ((cur_count as u64) << 32)
                                    | (cur_node_idx as u64),
                            )
                        };
                        (cur_node_idx, cur_count, depth) =
                            (unsafe { wp.offset_from(words_base) as u32 }, 0, depth + 1);
                        wp = unsafe { wp.add(1) };
                        if child_obj == $is_obj {
                            continue;
                        }
                        state_obj = child_obj;
                        continue $outer;
                    }
                } else {
                    unsafe {
                        parse_tape_primitive::<CLEAN, HAS_CTRL, SHORT_DOC, $is_obj>(
                            b,
                            pos,
                            bytes,
                            &mut tok_ptr,
                            &mut wp,
                            &mut tape.string_buf,
                            bs_block_bits,
                        )?
                    };
                }
                cur_count += 1;
                if !sep_or_close!($is_obj) {
                    close_and_unwind!($is_obj, $outer);
                }
            }
        };
    }
    'outer: loop {
        if state_obj {
            mode_loop!(true, 'outer);
        } else {
            mode_loop!(false, 'outer);
        }
    }
    unsafe { finish_tape_words(tok_ptr, tok_out, wp, words_base, &mut tape.words) };
    Ok(())
}
/// A `Copy` value handle inside a [`FlatArena`].
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub enum FlatValue {
    #[default]
    Null,
    Bool(bool),
    I64(i64),
    U64(u64),
    F64(f64),
    String(u32),
    Array(u32),
    Object(u32),
}
/// Owned, lifetime-free flat SOA JSON DOM.
#[derive(Clone, Debug, Default)]
pub struct FlatArena {
    string_bytes: Vec<u8>,
    string_spans: Vec<(u32, u32)>,
    key_index: StringIndex,
    entry_keys: Vec<u32>,
    entry_vals: Vec<FlatValue>,
    objects: Vec<(u32, u32)>,
    array_elems: Vec<FlatValue>,
    arrays: Vec<(u32, u32)>,
    root: FlatValue,
    dedup_pos: crate::bpath_prim::GenPosTable,
    dedup_seen: crate::bpath_prim::GenStamp,
}
impl FlatArena {
    crate::impl_methods!(
        pub fn new() -> Self => Self::default();
        pub fn clear(&mut self) => self.clear_vecs(8);
        #[inline] pub fn root(&self) -> FlatValue => self.root;
        #[inline] pub fn string_count(&self) -> usize => self.string_spans.len();
        pub fn num_objects(&self) -> usize => self.objects.len();
        pub(crate) fn string_bytes_len(&self) -> usize => self.string_bytes.len();
        #[inline] pub fn get_object(&self, obj_idx: u32) -> (&[u32], &[FlatValue]) => self.object_entries(obj_idx);
        #[inline] pub fn intern_str(&mut self, s: &str) -> u32 => self.intern_key_seeded_mode::<false>(s.as_bytes(), process_seeds()).0;
        #[inline] pub fn object_get(&self, obj_idx: u32, key: &str) -> Option<FlatValue> => self.object_get_hash(obj_idx, hash_bytes_seeded(key.as_bytes(), process_seeds()), key.as_bytes());
        #[inline] pub fn object_get_known(&self, obj_idx: u32, key: &KnownKey<'_>) -> Option<FlatValue> => self.object_get_hash(obj_idx, key.hash(), key.as_str().as_bytes());
    );
    fn clear_vecs(&mut self, key_cap: usize) {
        self.string_bytes.clear();
        self.string_spans.clear();
        self.key_index.reset_with_cap(key_cap);
        self.entry_keys.clear();
        self.entry_vals.clear();
        self.objects.clear();
        self.array_elems.clear();
        self.arrays.clear();
        self.root = FlatValue::Null;
    }
    #[inline]
    fn prepare_for_tokens(&mut self, n_tokens: usize, bytes_len: usize) {
        self.clear_vecs((n_tokens / 10).clamp(8, 131_072));
        self.string_bytes.reserve(bytes_len);
        self.string_spans.reserve(n_tokens / 4);
        self.entry_keys.reserve(n_tokens / 3);
        self.entry_vals.reserve(n_tokens / 3);
        self.objects.reserve(n_tokens / 12);
        self.array_elems.reserve(n_tokens / 4);
        self.arrays.reserve(n_tokens / 16);
    }
    #[inline(always)]
    pub fn get_string(&self, idx: u32) -> &str {
        let (s, l) = self.string_spans[idx as usize];
        unsafe { str::from_utf8_unchecked(&self.string_bytes[s as usize..s as usize + l as usize]) }
    }
    #[inline(always)]
    pub fn get_array(&self, idx: u32) -> &[FlatValue] {
        let (s, l) = self.arrays[idx as usize];
        &self.array_elems[s as usize..s as usize + l as usize]
    }
    #[inline(always)]
    fn push_raw_str(&mut self, raw: &[u8]) -> u32 {
        let (idx, start) = (
            self.string_spans.len() as u32,
            self.string_bytes.len() as u32,
        );
        crate::bpath_prim::fast_extend_bytes(&mut self.string_bytes, raw);
        crate::bpath_prim::fast_push(&mut self.string_spans, (start, raw.len() as u32));
        idx
    }
    #[inline(always)]
    fn lookup_key_hash(&self, hash: u64, key: &[u8]) -> Option<usize> {
        let (spans, sb) = (&self.string_spans, &self.string_bytes);
        self.key_index.lookup_with(hash, key, |i| {
            let (s, l) = spans[i];
            &sb[s as usize..s as usize + l as usize]
        })
    }
    #[inline(always)]
    fn intern_key_seeded_mode<const AES: bool>(
        &mut self,
        key: &[u8],
        seeds: (u64, u64),
    ) -> (u32, bool) {
        let hash = crate::intern::hash_bytes_seeded_mode::<AES>(key, seeds);
        let next_idx = self.string_spans.len();
        let (spans, sb) = (&self.string_spans, &self.string_bytes);
        let (idx, existed) = self.key_index.intern_with(hash, key, next_idx, |i| {
            let (s, l) = spans[i];
            &sb[s as usize..s as usize + l as usize]
        });
        if !existed {
            self.push_raw_str(key);
        }
        (idx as u32, existed)
    }
    #[inline(always)]
    pub(crate) fn object_entries(&self, obj_idx: u32) -> (&[u32], &[FlatValue]) {
        let (s, l) = self.objects[obj_idx as usize];
        let (s, e) = (s as usize, s as usize + l as usize);
        (&self.entry_keys[s..e], &self.entry_vals[s..e])
    }
    #[inline]
    fn object_get_hash(&self, obj_idx: u32, hash: u64, key: &[u8]) -> Option<FlatValue> {
        let key_idx = self.lookup_key_hash(hash, key)? as u32;
        let (ks, vs) = self.object_entries(obj_idx);
        find_u32_pos(ks, key_idx).map(|p| vs[p])
    }
    #[inline]
    fn object_get_ref(&self, obj_idx: u32, key: &str) -> Option<&FlatValue> {
        let hash = hash_bytes_seeded(key.as_bytes(), process_seeds());
        let key_idx = self.lookup_key_hash(hash, key.as_bytes())? as u32;
        let (ks, vs) = self.object_entries(obj_idx);
        find_u32_pos(ks, key_idx).map(|p| &vs[p])
    }
    #[inline]
    pub fn to_json_into(&self, out: &mut Vec<u8>) {
        out.clear();
        crate::serialize::serialize_flat_into(self.root, self, out);
    }
    #[inline]
    pub fn to_json_string(&self) -> String {
        let mut out = Vec::new();
        self.to_json_into(&mut out);
        unsafe { String::from_utf8_unchecked(out) }
    }
    /// Parallel serializer over top-level container elements when `len >= 64` and `string_bytes >= 256 KiB`.
    pub fn to_json_string_par(&self) -> String {
        let top_len = self.root.len(self);
        let threads = crate::pool::effective_threads();
        if threads <= 1 || top_len < 64 || self.string_bytes.len() < 262_144 {
            return self.to_json_string();
        }
        let n_chunks = (threads * 2).min(top_len / 16).max(2);
        let step = top_len.div_ceil(n_chunks);
        let pool = crate::pool::global_pool();
        let chunks: Vec<Vec<u8>> = match self.root {
            FlatValue::Array(idx) => {
                let items = self.get_array(idx);
                pool.par_map_indexed(items.len().div_ceil(step), 2, &|cidx, _: &mut ()| {
                    let s = cidx * step;
                    let e = (s + step).min(items.len());
                    let mut part = Vec::with_capacity((e - s) * 16);
                    crate::serialize::serialize_flat_array_chunk_into(
                        &items[s..e],
                        self,
                        s == 0,
                        e == items.len(),
                        &mut part,
                    );
                    part
                })
            }
            FlatValue::Object(idx) => {
                let (ks, vs) = self.object_entries(idx);
                pool.par_map_indexed(ks.len().div_ceil(step), 2, &|cidx, _: &mut ()| {
                    let s = cidx * step;
                    let e = (s + step).min(ks.len());
                    let mut part = Vec::with_capacity((e - s) * 24);
                    crate::serialize::serialize_flat_object_chunk_into(
                        &ks[s..e],
                        &vs[s..e],
                        self,
                        s == 0,
                        e == ks.len(),
                        &mut part,
                    );
                    part
                })
            }
            _ => return self.to_json_string(),
        };
        crate::index_parser::par_join_json(chunks)
    }
    #[inline]
    pub fn object_iter(&self, obj_idx: u32) -> impl Iterator<Item = (&str, FlatValue)> + '_ {
        let (s, l) = self.objects[obj_idx as usize];
        let (s, e) = (s as usize, s as usize + l as usize);
        self.entry_keys[s..e]
            .iter()
            .zip(&self.entry_vals[s..e])
            .map(|(&k, &v)| (self.get_string(k), v))
    }
}
const NULL_FLAT_VALUE: FlatValue = FlatValue::Null;
impl core::str::FromStr for FlatArena {
    type Err = JsonParseError;
    #[inline]
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        parse_flat(s)
    }
}
impl core::ops::Index<&str> for FlatArena {
    type Output = FlatValue;
    #[inline]
    fn index(&self, key: &str) -> &Self::Output {
        match self.root {
            FlatValue::Object(obj_idx) => self
                .object_get_ref(obj_idx, key)
                .unwrap_or(&NULL_FLAT_VALUE),
            _ => &NULL_FLAT_VALUE,
        }
    }
}
impl core::ops::Index<usize> for FlatArena {
    type Output = FlatValue;
    #[inline]
    fn index(&self, index: usize) -> &Self::Output {
        match self.root {
            FlatValue::Array(arr_idx) => self
                .get_array(arr_idx)
                .get(index)
                .unwrap_or(&NULL_FLAT_VALUE),
            _ => &NULL_FLAT_VALUE,
        }
    }
}
impl FlatArena {
    #[cold]
    #[inline(never)]
    fn dedup_object_in_place(&mut self, start: usize, count: usize) -> usize {
        let mut out_n = 0usize;
        if count > 64 {
            let cap = (count * 2).next_power_of_two();
            let epoch = u64::from(self.dedup_pos.begin(cap)) << 32;
            let table = self.dedup_pos.entries_mut();
            let mask = cap - 1;
            for i in 0..count {
                let (k, v) = (self.entry_keys[start + i], self.entry_vals[start + i]);
                let mut slot = ((k.wrapping_mul(0x9E37_79B9)) as usize) & mask;
                loop {
                    let cur = unsafe { *table.get_unchecked(slot) };
                    if (cur & 0xFFFF_FFFF_0000_0000) != epoch {
                        unsafe {
                            *table.get_unchecked_mut(slot) = epoch | (out_n as u64);
                        }
                        self.entry_keys[start + out_n] = k;
                        self.entry_vals[start + out_n] = v;
                        out_n += 1;
                        break;
                    }
                    let pos = (cur as u32) as usize;
                    if self.entry_keys[start + pos] == k {
                        self.entry_vals[start + pos] = v;
                        break;
                    }
                    slot = (slot + 1) & mask;
                }
            }
        } else {
            let ek_ptr = unsafe { self.entry_keys.as_mut_ptr().add(start) };
            let ev_ptr = unsafe { self.entry_vals.as_mut_ptr().add(start) };
            let mut bloom = 0u64;
            for i in 0..count {
                let (k, v) = unsafe { (*ek_ptr.add(i), *ev_ptr.add(i)) };
                let bit = 1u64 << (k & 63);
                if (bloom & bit) != 0
                    && let Some(pos) = unsafe { core::slice::from_raw_parts(ek_ptr, out_n) }
                        .iter()
                        .position(|&ek| ek == k)
                {
                    unsafe { ev_ptr.add(pos).write(v) };
                    continue;
                }
                bloom |= bit;
                unsafe {
                    ek_ptr.add(out_n).write(k);
                    ev_ptr.add(out_n).write(v);
                }
                out_n += 1;
            }
        }
        if out_n < count && self.entry_keys.len() == start + count {
            self.entry_keys.truncate(start + out_n);
            self.entry_vals.truncate(start + out_n);
        }
        out_n
    }
}
impl FlatValue {
    crate::impl_num_accessors!(self, as_number);
    crate::impl_methods!(
        pub fn is_null(&self) -> bool => matches!(self, FlatValue::Null);
        pub fn is_bool(&self) -> bool => matches!(self, FlatValue::Bool(_));
        pub fn is_number(&self) -> bool => matches!(self, FlatValue::I64(_) | FlatValue::U64(_) | FlatValue::F64(_));
        pub fn is_string(&self) -> bool => matches!(self, FlatValue::String(_));
        pub fn is_array(&self) -> bool => matches!(self, FlatValue::Array(_));
        pub fn is_object(&self) -> bool => matches!(self, FlatValue::Object(_));
        pub fn as_bool(&self) -> Option<bool> => match *self { FlatValue::Bool(b) => Some(b), _ => None };
        pub fn as_str<'a>(&self, arena: &'a FlatArena) -> Option<&'a str> => match *self { FlatValue::String(i) => Some(arena.get_string(i)), _ => None };
        pub fn as_array<'a>(&self, arena: &'a FlatArena) -> Option<&'a [FlatValue]> => match *self { FlatValue::Array(i) => Some(arena.get_array(i)), _ => None };
        pub fn get(&self, arena: &FlatArena, key: &str) -> Option<FlatValue> => match *self { FlatValue::Object(i) => arena.object_get(i, key), _ => None };
        pub fn get_known(&self, arena: &FlatArena, key: &KnownKey<'_>) -> Option<FlatValue> => match *self { FlatValue::Object(i) => arena.object_get_known(i, key), _ => None };
        pub fn get_index(&self, arena: &FlatArena, index: usize) -> Option<FlatValue> => self.as_array(arena).and_then(|s| s.get(index).copied());
        pub fn is_empty(&self, arena: &FlatArena) -> bool => self.len(arena) == 0;
    );
    pub fn as_number(&self) -> Option<Number> {
        match *self {
            FlatValue::I64(n) => Some(Number::I64(n)),
            FlatValue::U64(n) => Some(Number::U64(n)),
            FlatValue::F64(n) => Some(Number::F64(n)),
            _ => None,
        }
    }
    pub fn len(&self, arena: &FlatArena) -> usize {
        match *self {
            FlatValue::Array(i) => arena.arrays[i as usize].1 as usize,
            FlatValue::Object(i) => arena.objects[i as usize].1 as usize,
            _ => 0,
        }
    }
}
#[inline(always)]
pub(crate) fn find_u32_pos(ks: &[u32], needle: u32) -> Option<usize> {
    #[cfg(all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ))]
    if ks.len() >= 8 && crate::detect::avx2() {
        #[target_feature(enable = "avx2")]
        unsafe fn avx2_find(ks: &[u32], needle: u32) -> Option<usize> {
            use crate::x86_arch::*;
            let tgt = _mm256_set1_epi32(needle as i32);
            let (mut i, ptr) = (0usize, ks.as_ptr());
            while i + 8 <= ks.len() {
                let v = unsafe { _mm256_loadu_si256(ptr.add(i) as *const __m256i) };
                let m = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v, tgt))) as u32;
                if m != 0 {
                    return Some(i + m.trailing_zeros() as usize);
                }
                i += 8;
            }
            ks[i..].iter().position(|&k| k == needle).map(|p| i + p)
        }
        return unsafe { avx2_find(ks, needle) };
    }
    #[cfg(all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ))]
    if ks.len() >= 4 {
        use crate::x86_arch::*;
        unsafe {
            let tgt = _mm_set1_epi32(needle as i32);
            let (mut i, ptr) = (0usize, ks.as_ptr());
            while i + 4 <= ks.len() {
                let v = _mm_loadu_si128(ptr.add(i) as *const __m128i);
                let m = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(v, tgt))) as u32;
                if m != 0 {
                    return Some(i + m.trailing_zeros() as usize);
                }
                i += 4;
            }
            return ks[i..].iter().position(|&k| k == needle).map(|p| i + p);
        }
    }
    ks.iter().position(|&k| k == needle)
}
impl fmt::Display for FlatArena {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_json_string())
    }
}
pub(crate) fn with_scratch_tape<R>(
    input: &str,
    scratch: &mut ParserScratch,
    f: impl FnOnce(&Tape<'_>) -> R,
) -> Result<R, JsonParseError> {
    let mut tape = core::mem::take(&mut scratch.tape).reset();
    let out = parse_tape_into(input, scratch, &mut tape).map(|()| f(&tape));
    scratch.tape = tape.reset();
    out
}
pub(crate) fn with_scratch_tape_bytes<R>(
    bytes: &[u8],
    scratch: &mut ParserScratch,
    f: impl FnOnce(&Tape<'_>) -> R,
) -> Result<R, JsonParseError> {
    let mut tape = core::mem::take(&mut scratch.tape).reset();
    let out = parse_tape_bytes_into(bytes, scratch, &mut tape).map(|()| f(&tape));
    scratch.tape = tape.reset();
    out
}
macro_rules! def_tape_walker {
    ($fn_name:ident, $Arena:ty, $Val:ty, $null:expr, $bool:expr, $i64:expr, $u64:expr, $f64:expr, $str:expr, $arr:expr, $obj:expr) => {
        #[inline]
        fn $fn_name<const AES: bool>(
            tape: &Tape<'_>,
            idx: usize,
            arena: &mut $Arena,
        ) -> ($Val, usize) {
            let w = unsafe { *tape.words.get_unchecked(idx) };
            match w >> 60 {
                $crate::tape::TAG_NULL => ($null, idx + 1),
                $crate::tape::TAG_FALSE => ($bool(false), idx + 1),
                $crate::tape::TAG_TRUE => ($bool(true), idx + 1),
                $crate::tape::TAG_I64_INLINE => ($i64(((w as i64) << 4) >> 4), idx + 1),
                $crate::tape::TAG_I64_EXT => ($i64(tape.words[idx + 1] as i64), idx + 2),
                $crate::tape::TAG_U64_EXT => ($u64(tape.words[idx + 1]), idx + 2),
                $crate::tape::TAG_F64 => ($f64(f64::from_bits(tape.words[idx + 1])), idx + 2),
                $crate::tape::TAG_ARRAY => {
                    let (end, len) = ((w as u32) as usize, ((w >> 32) & LEN28_MASK) as usize);
                    ($arr(arena, tape, idx + 1, end, len), end)
                }
                $crate::tape::TAG_OBJECT => {
                    let (end, count) = ((w as u32) as usize, ((w >> 32) & LEN28_MASK) as usize);
                    ($obj(arena, tape, idx + 1, end, count), end)
                }
                _ => {
                    let (s, nxt) = tape.resolve_str_at(idx).unwrap_or(("", idx + 1));
                    ($str(arena, s), nxt)
                }
            }
        }
    };
}
#[cfg(feature = "dom")]
pub(crate) use def_tape_walker;
def_tape_walker!(
    tape_to_flat_seeded,
    (FlatArena, (u64, u64)),
    FlatValue,
    FlatValue::Null,
    FlatValue::Bool,
    FlatValue::I64,
    FlatValue::U64,
    FlatValue::F64,
    |a: &mut (FlatArena, (u64, u64)), s: &str| FlatValue::String(a.0.push_raw_str(s.as_bytes())),
    |a: &mut (FlatArena, (u64, u64)), t: &Tape<'_>, mut c: usize, end: usize, len: usize| {
        let start = a.0.array_elems.len();
        a.0.array_elems.resize(start + len, FlatValue::Null);
        let mut i = 0usize;
        while c < end {
            let (v, nxt) = tape_to_flat_seeded::<AES>(t, c, a);
            c = nxt;
            a.0.array_elems[start + i] = v;
            i += 1;
        }
        if i < len && a.0.array_elems.len() == start + len {
            a.0.array_elems.truncate(start + i);
        }
        let arr_idx = a.0.arrays.len() as u32;
        crate::bpath_prim::fast_push(&mut a.0.arrays, (start as u32, i as u32));
        FlatValue::Array(arr_idx)
    },
    |a: &mut (FlatArena, (u64, u64)), t: &Tape<'_>, mut c: usize, end: usize, count: usize| {
        let start = a.0.entry_keys.len();
        a.0.entry_keys.resize(start + count, 0);
        a.0.entry_vals.resize(start + count, FlatValue::Null);
        let (mut i, mut obj_bloom, mut dup_cand) = (0usize, 0u64, false);
        let use_stamp = count > 32;
        let epoch = if use_stamp {
            a.0.dedup_seen.next_epoch(a.0.string_spans.len().max(64))
        } else {
            0
        };
        while c < end {
            let Some((k, vi)) = t.resolve_str_at(c) else {
                break;
            };
            let (kid, existed) = a.0.intern_key_seeded_mode::<AES>(k.as_bytes(), a.1);
            if use_stamp {
                if a.0.dedup_seen.mark_and_check(kid as usize, epoch) {
                    dup_cand = true;
                }
            } else {
                let bit = 1u64 << (kid & 63);
                dup_cand |= existed && (obj_bloom & bit) != 0;
                obj_bloom |= bit;
            }
            let (v, nxt) = tape_to_flat_seeded::<AES>(t, vi, a);
            a.0.entry_keys[start + i] = kid;
            a.0.entry_vals[start + i] = v;
            i += 1;
            c = nxt;
        }
        if i < count && a.0.entry_keys.len() == start + count {
            a.0.entry_keys.truncate(start + i);
            a.0.entry_vals.truncate(start + i);
        }
        let out_n = if !dup_cand {
            i
        } else {
            a.0.dedup_object_in_place(start, i)
        };
        let obj_idx = a.0.objects.len() as u32;
        crate::bpath_prim::fast_push(&mut a.0.objects, (start as u32, out_n as u32));
        FlatValue::Object(obj_idx)
    }
);

fn run_tape_to_flat(tape: &Tape<'_>, ctx: &mut (FlatArena, (u64, u64))) -> FlatValue {
    #[cfg(all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ))]
    {
        if crate::detect::bmi2_popcnt() && crate::detect::aes() {
            #[target_feature(enable = "bmi1,bmi2,lzcnt,popcnt,aes")]
            unsafe fn run_bmi_aes(tape: &Tape<'_>, ctx: &mut (FlatArena, (u64, u64))) -> FlatValue {
                tape_to_flat_seeded::<true>(tape, 0, ctx).0
            }
            return unsafe { run_bmi_aes(tape, ctx) };
        }
        if crate::detect::bmi2_popcnt() {
            #[target_feature(enable = "bmi1,bmi2,lzcnt,popcnt")]
            unsafe fn run_bmi(tape: &Tape<'_>, ctx: &mut (FlatArena, (u64, u64))) -> FlatValue {
                tape_to_flat_seeded::<false>(tape, 0, ctx).0
            }
            return unsafe { run_bmi(tape, ctx) };
        }
    }
    tape_to_flat_seeded::<false>(tape, 0, ctx).0
}
pub fn parse_flat(input: &str) -> Result<FlatArena, JsonParseError> {
    let mut flat = FlatArena::new();
    crate::pool::with_tls_scratch(|scratch| parse_flat_into(input, scratch, &mut flat))?;
    Ok(flat)
}
pub fn parse_flat_into(
    input: &str,
    scratch: &mut ParserScratch,
    arena: &mut FlatArena,
) -> Result<(), JsonParseError> {
    with_scratch_tape(input, scratch, |tape| {
        arena.prepare_for_tokens(tape.words.len(), input.len());
        let mut ctx = (core::mem::take(arena), process_seeds());
        ctx.0.root = run_tape_to_flat(tape, &mut ctx);
        *arena = ctx.0;
    })
}
/// Validate UTF-8 if needed (`!TRUST_UTF8`) and parse raw JSON `bytes` directly into `arena`.
pub fn parse_flat_bytes_into(
    bytes: &[u8],
    scratch: &mut ParserScratch,
    arena: &mut FlatArena,
) -> Result<(), JsonParseError> {
    with_scratch_tape_bytes(bytes, scratch, |tape| {
        arena.prepare_for_tokens(tape.words.len(), bytes.len());
        let mut ctx = (core::mem::take(arena), process_seeds());
        ctx.0.root = run_tape_to_flat(tape, &mut ctx);
        *arena = ctx.0;
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "dom")]
    use crate::{parse, to_string};
    #[cfg(feature = "dom")]
    use alloc::string::ToString;
    #[cfg(feature = "dom")]
    #[test]
    fn tape_and_flat_arena_match_arena_on_documents() {
        let (mut scratch, mut tape, mut flat) =
            (ParserScratch::new(), Tape::new(), FlatArena::new());
        const DOCS: &[&str] = &[
            "null",
            "true",
            "false",
            "-9223372036854775808",
            "18446744073709551615",
            "3.141592653589793",
            "[]",
            "{}",
            r#"{"a":1,"b":[true,null,"hi\nthere"],"c":{"nested":42},"a":2}"#,
            r#"{"emoji":"\ud83d\ude00","utf8":"café"}"#,
        ];
        for doc in DOCS {
            let want = {
                let a = parse(doc).unwrap();
                to_string(a.root(), &a)
            };
            parse_tape_into(doc, &mut scratch, &mut tape).unwrap();
            let a_t = parse(&tape.root().to_json_string()).unwrap();
            assert_eq!(to_string(a_t.root(), &a_t), want, "tape {doc}");
            parse_flat_into(doc, &mut scratch, &mut flat).unwrap();
            let a_f = parse(&flat.to_string()).unwrap();
            assert_eq!(to_string(a_f.root(), &a_f), want, "flat {doc}");
        }
    }
    #[test]
    fn flat_arena_large_object_and_known_key() {
        let mut doc = String::from("{");
        for i in 0..40 {
            if i > 0 {
                doc.push(',');
            }
            doc.push_str(&format!("\"k{i}\":{i}"));
        }
        doc.push_str(",\"k0\":999}");
        let flat = parse_flat(&doc).unwrap();
        let r = flat.root();
        assert_eq!(
            (
                r.get_known(&flat, &KnownKey::new("k0"))
                    .and_then(|v| v.as_i64()),
                r.get(&flat, "k39").and_then(|v| v.as_i64()),
                r.get(&flat, "missing")
            ),
            (Some(999), Some(39), None)
        );
    }
    #[test]
    fn tape_and_flat_reject_depth_129_and_malformed() {
        let deep = |n: usize| format!("{}1{}", "[".repeat(n), "]".repeat(n));
        assert!(
            parse_tape(&deep(128)).is_ok()
                && parse_tape(&deep(129)).is_err()
                && parse_flat(&deep(128)).is_ok()
                && parse_flat(&deep(129)).is_err()
        );
        for bad in ["", "   ", "{", "[1,]", "{\"a\":1,}", "12 34", "01", "1."] {
            assert!(
                parse_tape(bad).is_err() && parse_flat(bad).is_err(),
                "{bad:?}"
            );
        }
    }
    #[test]
    fn tape_get_and_array_iter() {
        let tape = parse_tape(r#"{"arr":[10,{"x":20},30],"dup":"first","dup":"second"}"#).unwrap();
        let (r, arr) = (tape.root(), tape.root().get("arr").unwrap());
        assert_eq!(
            (
                r.get("dup").and_then(|v| v.as_str()),
                r.get_first("dup").and_then(|v| v.as_str())
            ),
            (Some("second"), Some("first"))
        );
        assert_eq!(
            (
                arr.len(),
                arr.get_index(1).unwrap().get("x").unwrap().as_i64(),
                arr.get_index(2).unwrap().as_i64()
            ),
            (3, Some(20), Some(30))
        );
    }
    #[test]
    fn tape_serialization_escapes_long_strings_numbers_and_subtrees() {
        let (la, lb) = ("x".repeat(70), "y".repeat(70));
        let doc = format!(
            concat!(
                r#"{{"empty":"","clean":"hello","ctrl":"a\nb\rc\td\"e\\f\b\f\u0001","long_esc":"{}\"mid{}\nend","long_clean":"{}","#,
                r#""ints":[0,-1,42,-9223372036854775808,18446744073709551615],"floats":[0.0,-0.0,1.25,-123.5,1e-5,1e20],"pairs":[[1.5,2.5],[-3.5,4.5]],"empty_arr":[],"empty_obj":{{}}}}"#
            ),
            la, lb, la
        );
        let (rt, mut buf) = (parse_tape(&doc).unwrap(), Vec::new());
        let rv = rt.root();
        let s1 = rv.to_json_string();
        rv.to_json_into(&mut buf);
        assert_eq!(s1.as_bytes(), buf.as_slice());
        #[cfg(feature = "dom")]
        {
            let (a0, a1) = (parse(&doc).unwrap(), parse(&s1).unwrap());
            assert_eq!(to_string(a1.root(), &a1), to_string(a0.root(), &a0));
        }
        assert_eq!(
            (
                rv.get("pairs")
                    .unwrap()
                    .get_index(1)
                    .unwrap()
                    .to_json_string()
                    .as_str(),
                rv.get("empty_arr").unwrap().to_json_string().as_str(),
                rv.get("empty_obj").unwrap().to_json_string().as_str()
            ),
            ("[-3.5,4.5]", "[]", "{}")
        );
        assert_eq!(
            (
                rv.get("ints").unwrap().get_index(0).unwrap().as_i64(),
                rv.get("ints").unwrap().get_index(4).unwrap().as_u64()
            ),
            (Some(0), Some(u64::MAX))
        );
        for esc_off in [0usize, 5, 63, 64, 65, 129] {
            let s = format!(
                "{}\n{}",
                "a".repeat(esc_off),
                "b".repeat(140usize.saturating_sub(esc_off))
            );
            let wrapped = format!(r#"{{"s":"{}"}}"#, s.replace('\n', "\\n"));
            let rt = parse_tape(&wrapped).unwrap();
            let (ser, mut v) = (rt.root().to_json_string(), Vec::new());
            rt.root().to_json_into(&mut v);
            assert!(
                ser.as_bytes() == v.as_slice()
                    && parse_tape(&ser)
                        .unwrap()
                        .root()
                        .get("s")
                        .and_then(|x| x.as_str())
                        == Some(s.as_str())
            );
        }
    }
    #[cfg(feature = "query")]
    #[test]
    fn tape_pointer_uses_last_wins_on_duplicate_keys() {
        let t = parse_tape(r#"{"dup":"first","other":1,"dup":"second"}"#).unwrap();
        assert_eq!(
            (
                t.root().get_first("dup").and_then(|v| v.as_str()),
                t.root().get("dup").and_then(|v| v.as_str()),
                t.at_pointer("/dup").unwrap().as_str(),
                t.root().at_pointer("/dup").unwrap().as_str()
            ),
            (
                Some("first"),
                Some("second"),
                Some("second"),
                Some("second")
            )
        );
    }
    #[test]
    fn tape_unescape_swar_unicode_surrogates_and_errors() {
        let doc = concat!(
            r#"{"empty":"","mix":"prefix_0123456789_\u0041\u00e9\u540D\uD83D\uDE0B"#,
            r#"\n\r\t\"\\\/\b\f_tail_exceeding_64_bytes_0123456789abcdef0123456789abcdef"}"#
        );
        let t = parse_tape(doc).unwrap();
        assert_eq!(
            (
                t.root().get("empty").and_then(|v| v.as_str()),
                t.root().get("mix").and_then(|v| v.as_str())
            ),
            (
                Some(""),
                Some(
                    "prefix_0123456789_Aé名😋\n\r\t\"\\/\x08\x0c_tail_exceeding_64_bytes_0123456789abcdef0123456789abcdef"
                )
            )
        );
        for bad in [
            r#"{"k":"\q"}"#,
            r#"{"k":"\u123"}"#,
            r#"{"k":"\uD800"}"#,
            r#"{"k":"\uDC00"}"#,
            r#"{"k":"\uD800\u0041"}"#,
            r#"{"k":"\"#,
        ] {
            assert!(parse_tape(bad).is_err(), "{bad}");
        }
    }
    #[test]
    fn tape_ndjson_batch_multi_window_crlf_primitives_and_errors() {
        let mut nd = String::new();
        for i in 0..3_200usize {
            if i % 2 == 0 {
                nd.push_str(&format!(r#"{{"id":{i},"ok":true,"arr":[]}}"#));
                nd.push_str("\r\n");
            } else {
                nd.push_str(&format!(r#"{{"id":{i},"txt":"a\nb","obj":{{}}}}"#));
                nd.push('\n');
            }
            if i % 500 == 0 {
                nd.push_str("\n  \r\n");
            }
        }
        nd.push_str("42\ntrue\n\"done\"\n");
        let (mut sc, mut tape, mut sum, mut count) =
            (ParserScratch::new(), Tape::new(), 0u64, 0usize);
        for_each_ndjson_tape_batch(&nd, &mut sc, &mut tape, |tp| {
            if let Some(id) = tp.root().get("id").and_then(|v| v.as_u64()) {
                sum += id;
            }
            count += 1;
        })
        .unwrap();
        assert_eq!((count, sum), (3203, (0..3200u64).sum()));
        assert!(for_each_ndjson_tape_batch("   \n\n  \r\n", &mut sc, &mut tape, |_| {}).is_ok());
        assert!(
            for_each_ndjson_tape_batch("{\"a\":1}\n{\"a\":}\n", &mut sc, &mut tape, |_| {})
                .is_err()
        );

        let mut u_nd = Vec::new();
        for i in 0..1_200usize {
            u_nd.extend_from_slice(
                format!(
                    r#"{{"id":{i},"txt":"日本語😀_{i}","pad":"abcdefghijklmnopqrstuvwxyz012345"}}"#
                )
                .as_bytes(),
            );
            u_nd.push(if i % 3 == 0 { b'\r' } else { b'\n' });
            if i % 3 == 0 {
                u_nd.push(b'\n');
            }
        }
        let mut b_count = 0usize;
        let mut b_sum = 0u64;
        for_each_ndjson_tape_batch_bytes(&u_nd, &mut sc, &mut tape, |tp| {
            b_sum += tp.root().get("id").and_then(|v| v.as_u64()).unwrap_or(0);
            b_count += 1;
        })
        .unwrap();
        assert_eq!((b_count, b_sum), (1_200, (0..1_200u64).sum()));
        assert!(
            for_each_ndjson_tape_batch_bytes(b"   \n\x80\n", &mut sc, &mut tape, |_| {}).is_err()
        );
        let mut bad_tail = u_nd.clone();
        bad_tail.extend_from_slice(b"{\"id\":0,\"bad\":\"\xFF\"}\n");
        assert!(for_each_ndjson_tape_batch_bytes(&bad_tail, &mut sc, &mut tape, |_| {}).is_err());
    }
    #[test]
    fn tape_numeric_array_fast_loop_and_consecutive_unicode_escapes() {
        let pure = r#"[-12, 0, 1.5, -0.25, 3.141592653589793, 999999999999999999]"#;
        let tp_pure = parse_tape(pure).unwrap();
        let got_pure: Vec<f64> = tp_pure
            .root()
            .array_iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        assert_eq!(
            got_pure,
            [-12.0, 0.0, 1.5, -0.25, core::f64::consts::PI, 1e18]
        );

        let mixed = r#"[[1, 2, -3.5], 4, "str", 5.5, [6, 7], {"k": 8}, -9, true]"#;
        let tp_mixed = parse_tape(mixed).unwrap();
        #[cfg(feature = "dom")]
        {
            let arena_mixed = crate::parse(mixed).unwrap();
            assert_eq!(
                tp_mixed.root().to_json_string(),
                crate::to_string(arena_mixed.root(), &arena_mixed)
            );
        }
        #[cfg(not(feature = "dom"))]
        assert_eq!(
            tp_mixed.root().to_json_string(),
            r#"[[1,2,-3.5],4,"str",5.5,[6,7],{"k":8},-9,true]"#
        );

        for bad in [
            "[1,]",
            "[1, 2",
            "[1 2]",
            "[1, , 2]",
            "{\"k\":\"\\u65E5\\u672C\\u0041\"}x",
            "{\"k\":\"\\u65E5\\uZZZZ\"}",
            "{\"k\":\"\\u65E5\\uD800\"}",
            "{\"k\":\"\\u65E5\\uDC00\"}",
        ] {
            assert!(parse_tape(bad).is_err(), "{bad}");
        }

        let u_doc = r#"{"ja":"\u65E5\u672C\u8A9E\u30C6\u30B9\u30C8\uD83D\uDE00\u0041\u00E9"}"#;
        let tp_u = parse_tape(u_doc).unwrap();
        assert_eq!(
            tp_u.root().get("ja").and_then(|v| v.as_str()),
            Some("日本語テスト😀Aé")
        );

        let mut nd = String::new();
        for i in 0..1_200usize {
            nd.push_str(&format!(
                r#"{{"id":{i},"s":"\u65E5\u672C_{i}_end","pad":"abcdefghijklmnopqrstuvwxyz0123456789"}}"#
            ));
            nd.push('\n');
        }
        assert!(nd.len() > 70 * 1024);
        let (mut sc, mut tape, mut count, mut bad_u) =
            (ParserScratch::new(), Tape::new(), 0usize, 0usize);
        for_each_ndjson_tape_batch(&nd, &mut sc, &mut tape, |tp| {
            let expected = format!("日本_{count}_end");
            if tp.root().get("s").and_then(|v| v.as_str()) != Some(expected.as_str()) {
                bad_u += 1;
            }
            count += 1;
        })
        .unwrap();
        assert_eq!((count, bad_u), (1_200, 0));
    }
    #[test]
    fn tape_pretty_literals_eight_space_quotes_and_eof_numeric_arrays() {
        let mut doc = String::from("{\n");
        for spaces in [0usize, 1, 7, 8, 9, 16, 24] {
            let pad = " ".repeat(spaces);
            doc.push_str(&format!(
                "  \"s{spaces}\": \"v{spaces}\"\n{pad},\n  \"n{spaces}\": null\n{pad},\n  \"t{spaces}\": true\n{pad},\n  \"f{spaces}\": false\n{pad},\n"
            ));
        }
        doc.push_str("  \"last\": \"end\"\n                }");
        let tp = parse_tape(&doc).unwrap();
        let root = tp.root();
        for spaces in [0usize, 1, 7, 8, 9, 16, 24] {
            assert_eq!(
                root.get(&format!("s{spaces}")).and_then(|v| v.as_str()),
                Some(format!("v{spaces}").as_str())
            );
            assert!(root.get(&format!("n{spaces}")).unwrap().is_null());
            assert_eq!(
                root.get(&format!("t{spaces}")).and_then(|v| v.as_bool()),
                Some(true)
            );
            assert_eq!(
                root.get(&format!("f{spaces}")).and_then(|v| v.as_bool()),
                Some(false)
            );
        }
        assert_eq!(root.get("last").and_then(|v| v.as_str()), Some("end"));
        for lit_ok in [
            "true",
            "true\n    ",
            "false\r\n\t ",
            "null\n        ",
            "[\n  true\n        ,\n  false\n        ,\n  null\n        ]",
        ] {
            assert!(parse_tape(lit_ok).is_ok(), "{lit_ok:?}");
        }
        for lit_bad in [
            "trueX",
            "null1",
            "false0",
            "true\n   x",
            "false\n   x",
            "null\n   x",
            "true\x01",
        ] {
            assert!(parse_tape(lit_bad).is_err(), "{lit_bad:?}");
        }
        let arr_body = "[1,-2,345,-67.89,123456789,0,42]";
        for trail in [0usize, 1, 7, 8, 9, 16] {
            let s = format!("{arr_body}{}", " ".repeat(trail));
            let t = parse_tape(&s).unwrap();
            let got: Vec<f64> = t.root().array_iter().map(|v| v.as_f64().unwrap()).collect();
            assert_eq!(got, [1.0, -2.0, 345.0, -67.89, 123456789.0, 0.0, 42.0]);
        }
    }
    #[test]
    fn bytes_par_serialize_and_ndjson_par() {
        let mut s = String::from("[");
        let mut nd = String::new();
        for i in 0..1_200 {
            if i > 0 {
                s.push(',');
            }
            let row = format!("{{\"id\":{i},\"name\":\"user_{i}\"}}");
            s.push_str(&row);
            nd.push_str(&row);
            nd.push('\n');
        }
        s.push(']');
        let (mut sc, mut t, mut f) = (ParserScratch::new(), Tape::new(), FlatArena::new());
        parse_tape_bytes_into(s.as_bytes(), &mut sc, &mut t).unwrap();
        assert_eq!(t.to_json_string_par(), t.root().to_json_string());
        parse_flat_bytes_into(s.as_bytes(), &mut sc, &mut f).unwrap();
        assert_eq!(f.to_json_string_par(), f.to_json_string());
        assert!(parse_tape_bytes_into(b"[\xff]", &mut sc, &mut t).is_err());
        assert!(parse_flat_bytes_into(b"[\xff]", &mut sc, &mut f).is_err());
        let cnt = core::sync::atomic::AtomicUsize::new(0);
        for_each_ndjson_tape_batch_par(&nd, |_, _| {
            cnt.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        })
        .unwrap();
        assert_eq!(cnt.load(core::sync::atomic::Ordering::Relaxed), 1_200);
    }
    #[test]
    #[should_panic(expected = "Tape is empty")]
    fn empty_tape_root_panics_safely() {
        let t = Tape::new();
        let _ = t.root();
    }
    #[test]
    fn ergonomic_traits_and_exact_ndjson_window_and_unterminated_diagnostics() {
        let fa: FlatArena = r#"{"user":"ada","scores":[10,20]}"#.parse().unwrap();
        assert_eq!(fa.to_string(), r#"{"user":"ada","scores":[10,20]}"#);
        assert!(matches!(fa["user"], FlatValue::String(_)));
        assert_eq!(fa["missing"], FlatValue::Null);
        let fa_arr: FlatArena = "[100,200]".parse().unwrap();
        assert_eq!(fa_arr[1], FlatValue::I64(200));
        assert_eq!(fa_arr[9], FlatValue::Null);

        let tp = parse_tape(r#"{"k":42}"#).unwrap();
        assert_eq!(tp.to_string(), r#"{"k":42}"#);
        assert_eq!(tp.root().to_string(), r#"{"k":42}"#);

        #[cfg(feature = "dom")]
        {
            let ar: crate::value::Arena = r#"{"a":7}"#.parse().unwrap();
            assert_eq!(ar.to_string(), r#"{"a":7}"#);
            assert_eq!(ar["a"], crate::value::Value::I64(7));
            assert_eq!(ar["missing"], crate::value::Value::Null);
        }

        // Unterminated string reports the opening quote's actual line and column (not 1:1).
        let unterm = "{\n  \"ok\": 1,\n  \"broken\": \"unclosed\n}";
        let uerr = parse_tape(unterm).unwrap_err();
        assert_eq!(uerr.line, 3);
        assert_eq!(uerr.col, 13);

        // Multi-window NDJSON (> 70 KiB) reports global file line number on error in window 2+.
        let mut nd = String::new();
        for i in 0..1_500usize {
            nd.push_str(&format!(
                "{{\"id\":{i},\"pad\":\"0123456789abcdef0123456789abcdef\"}}\n"
            ));
        }
        nd.push_str("{\"id\":bad_token}\n");
        let (mut sc, mut t) = (ParserScratch::new(), Tape::new());
        let werr = for_each_ndjson_tape_batch(&nd, &mut sc, &mut t, |_| {}).unwrap_err();
        assert_eq!(werr.line, 1_501);
    }
}
