// SPDX-License-Identifier: AGPL-3.0-only

//! Lazily navigated Stage-1 On-Demand cursors (`Ondemand` and `LazyOndemand`) (`std`).
use crate::index_parser::{
    ParserScratch, check_doc_bytes, check_doc_len, decode_string, error_at, error_at_static,
    find_backslash_swar, find_ctrl_swar, scan_escapes,
};
use crate::json_scan::{self, CompactIndex, SlimBitmasks};
use crate::numparse::{
    mark_non_digits, parse_eight_digits_swar_u64, parse_number_f64_bounded,
    parse_number_ptr_bounded, validate_number_ptr_bounded,
};
use crate::parser::JsonParseError;
use crate::tape::{check_literal_ws, closing_quote_from_next};
use crate::value::Number;
use alloc::{borrow::Cow, format, string::String, vec, vec::Vec};
use core::str;
const MAX_DEPTH: u32 = 128;
#[inline(always)]
pub(crate) fn fast_uint_digits(
    doc: &[u8],
    start: usize,
    end: usize,
    max_digits: usize,
) -> Option<u64> {
    if start >= end {
        return None;
    }
    let b = unsafe { *doc.get_unchecked(start) };
    if b == b'0' {
        return (start + 1 == end
            || doc[start + 1..end]
                .iter()
                .all(|&w| json_scan::is_whitespace(w)))
        .then_some(0);
    }
    if !b.is_ascii_digit() {
        return None;
    }
    let avail = end - start;
    let mut acc = u64::from(b - b'0');
    let mut i = start + 1;
    if avail >= 8 && max_digits >= 8 {
        let v8 = u64::from_le(unsafe { (doc.as_ptr().add(start) as *const u64).read_unaligned() });
        let non = mark_non_digits(v8);
        if non == 0 {
            acc = parse_eight_digits_swar_u64(v8);
            i = start + 8;
            if avail >= 16 && max_digits >= 16 {
                let v8_2 = u64::from_le(unsafe {
                    (doc.as_ptr().add(start + 8) as *const u64).read_unaligned()
                });
                let non2 = mark_non_digits(v8_2);
                if non2 == 0 {
                    acc = acc
                        .wrapping_mul(100_000_000)
                        .wrapping_add(parse_eight_digits_swar_u64(v8_2));
                    i = start + 16;
                } else {
                    let dc2 = (non2.trailing_zeros() >> 3) as usize;
                    if 8 + dc2 > max_digits {
                        return None;
                    }
                    if dc2 > 0 {
                        acc = acc
                            .wrapping_mul(crate::numparse::POW10_U64[dc2])
                            .wrapping_add(parse_eight_digits_swar_u64(v8_2 << (64 - 8 * dc2)));
                    }
                    return (start + 8 + dc2 == end
                        || doc[start + 8 + dc2..end]
                            .iter()
                            .all(|&w| json_scan::is_whitespace(w)))
                    .then_some(acc);
                }
            }
        } else {
            let dc = (non.trailing_zeros() >> 3) as usize;
            if dc > max_digits {
                return None;
            }
            acc = parse_eight_digits_swar_u64(v8 << (64 - 8 * dc));
            return (start + dc == end
                || doc[start + dc..end]
                    .iter()
                    .all(|&w| json_scan::is_whitespace(w)))
            .then_some(acc);
        }
    }
    let limit = start + max_digits;
    while i < end {
        let d = unsafe { *doc.get_unchecked(i) };
        if d.is_ascii_digit() {
            if i >= limit {
                return None;
            }
            acc = acc * 10 + u64::from(d - b'0');
            i += 1;
        } else {
            break;
        }
    }
    if i == end || doc[i..end].iter().all(|&w| json_scan::is_whitespace(w)) {
        Some(acc)
    } else {
        None
    }
}
#[inline(always)]
fn trim_scalar_end(doc: &[u8], start: usize, mut end: usize) -> usize {
    while end > start && json_scan::is_whitespace(doc[end - 1]) {
        end -= 1;
    }
    end
}
/// SoA + SIMD diodic key filter for On-Demand object traversal.
#[derive(Clone, Debug)]
pub struct KeyChoker {
    len_mask: u64,
    has_long: bool,
    min_len: usize,
    clean_targets: bool,
    prefixes: Vec<u64>,
    masks: Vec<u64>,
    lens: Vec<usize>,
    keys: Vec<String>,
}
impl KeyChoker {
    /// Build a diodic filter matching any key in `keys`.
    pub fn new(keys_in: &[&str]) -> Self {
        let n = keys_in.len();
        let (mut len_mask, mut has_long, mut min_len, mut clean_targets) =
            (0u64, false, usize::MAX, true);
        let (mut prefixes, mut masks, mut lens, mut keys) = (
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
        );
        for &k in keys_in {
            let b = k.as_bytes();
            min_len = min_len.min(b.len());
            if b.iter().any(|&c| c == b'\\' || c < 0x20) {
                clean_targets = false;
            }
            if b.len() < 64 {
                len_mask |= 1u64 << b.len();
            } else {
                has_long = true;
            }
            let pn = b.len().min(8);
            let mask = if pn == 8 {
                u64::MAX
            } else {
                (1u64 << (8 * pn)) - 1
            };
            prefixes.push(load_prefix_u64(b) & mask);
            masks.push(mask);
            lens.push(b.len());
            keys.push(String::from(k));
        }
        Self {
            len_mask,
            has_long,
            min_len,
            clean_targets,
            prefixes,
            masks,
            lens,
            keys,
        }
    }
    #[inline(always)]
    fn accepts_len(&self, len: usize) -> bool {
        if len < 64 {
            (self.len_mask & (1u64 << len)) != 0
        } else {
            self.has_long
        }
    }
    #[inline(always)]
    unsafe fn entry_matches(&self, idx: usize, len: usize, cand_u64: u64, rest: &[u8]) -> bool {
        unsafe {
            *self.lens.get_unchecked(idx) == len
                && (cand_u64 & *self.masks.get_unchecked(idx)) == *self.prefixes.get_unchecked(idx)
                && (len <= 8 || rest == &self.keys.get_unchecked(idx).as_bytes()[8..])
        }
    }
    #[inline(always)]
    #[allow(clippy::manual_find)]
    fn match_prefix(&self, len: usize, cand_u64: u64, rest: &[u8]) -> Option<usize> {
        let n = self.keys.len();
        for idx in 0..n {
            if unsafe { self.entry_matches(idx, len, cand_u64, rest) } {
                return Some(idx);
            }
        }
        None
    }
    /// Return the matched slot index in `keys` if `candidate` matches an entry.
    #[inline(always)]
    pub fn match_bytes(&self, candidate: &[u8]) -> Option<usize> {
        if self.keys.len() == 1 {
            return (candidate == self.keys[0].as_bytes()).then_some(0);
        }
        let len = candidate.len();
        if !self.accepts_len(len) {
            return None;
        }
        let rest = if len > 8 { &candidate[8..] } else { &[] };
        self.match_prefix(len, load_prefix_u64(candidate), rest)
    }
    #[inline(always)]
    fn load_in_doc(doc: &[u8], start: usize, len: usize) -> (u64, &[u8]) {
        let cand_u64 = if start + 8 <= doc.len() {
            u64::from_le(unsafe { (doc.as_ptr().add(start) as *const u64).read_unaligned() })
        } else {
            load_prefix_u64(unsafe { doc.get_unchecked(start..start + len) })
        };
        let rest = if len > 8 {
            unsafe { doc.get_unchecked(start + 8..start + len) }
        } else {
            &[]
        };
        (cand_u64, rest)
    }
    #[inline(always)]
    fn match_in_doc(&self, doc: &[u8], start: usize, len: usize) -> Option<usize> {
        if self.keys.len() == 1 {
            if len != self.lens[0] {
                return None;
            }
            let (cand_u64, rest) = Self::load_in_doc(doc, start, len);
            return unsafe { self.entry_matches(0, len, cand_u64, rest) }.then_some(0);
        }
        if !self.accepts_len(len) {
            return None;
        }
        let (cand_u64, rest) = Self::load_in_doc(doc, start, len);
        self.match_prefix(len, cand_u64, rest)
    }
}
#[inline(always)]
fn load_prefix_u64(b: &[u8]) -> u64 {
    if b.len() >= 8 {
        return u64::from_le(unsafe { (b.as_ptr() as *const u64).read_unaligned() });
    }
    b.iter()
        .enumerate()
        .fold(0u64, |v, (i, &byte)| v | (u64::from(byte) << (i * 8)))
}
#[inline(always)]
fn short_span_word(doc: &[u8], cs: usize, len: usize) -> Option<u64> {
    if len == 0 {
        return Some(0x8080_8080_8080_8080);
    }
    if len <= 8 && cs + 8 <= doc.len() {
        let raw = u64::from_le(unsafe { (doc.as_ptr().add(cs) as *const u64).read_unaligned() });
        let mask = u64::MAX >> (64 - len * 8);
        return Some((raw & mask) | (!mask & 0x8080_8080_8080_8080));
    }
    None
}
#[inline(always)]
fn check_span_ctrl(
    doc: &[u8],
    cs: usize,
    len: usize,
    has_ctrl: bool,
) -> Result<(), JsonParseError> {
    if !has_ctrl {
        return Ok(());
    }
    if let Some(w) = short_span_word(doc, cs, len)
        && ((w.wrapping_sub(0x2020_2020_2020_2020)) & !w & 0x8080_8080_8080_8080) == 0
    {
        return Ok(());
    }
    if let Some(rel) = find_ctrl_swar(unsafe { doc.get_unchecked(cs..cs + len) }) {
        return Err(error_at_static(
            doc,
            cs + rel,
            "Unescaped control character in string",
        ));
    }
    Ok(())
}
#[inline(always)]
fn span_has_bs(doc: &[u8], cs: usize, len: usize, has_bs: bool) -> bool {
    if !has_bs || len == 0 {
        return false;
    }
    if let Some(w) = short_span_word(doc, cs, len) {
        let x = w ^ 0x5C5C_5C5C_5C5C_5C5C;
        return ((x.wrapping_sub(0x0101_0101_0101_0101)) & !x & 0x8080_8080_8080_8080) != 0;
    }
    find_backslash_swar(unsafe { doc.get_unchecked(cs..cs + len) }).is_some()
}
#[inline(always)]
fn key_matches_bytes(
    doc: &[u8],
    raw: &[u8],
    cs: usize,
    target: &[u8],
    target_has_bs: bool,
    has_bs: bool,
    has_ctrl: bool,
) -> Result<bool, JsonParseError> {
    if !has_bs && !has_ctrl {
        return Ok(raw == target);
    }
    check_span_ctrl(doc, cs, raw.len(), has_ctrl)?;
    if raw.len() == target.len() {
        Ok(raw == target && (!has_bs || !target_has_bs || find_backslash_swar(raw).is_none()))
    } else if raw.len() > target.len() && has_bs && find_backslash_swar(raw).is_some() {
        Ok(decode_string(raw, cs, doc)?.as_bytes() == target)
    } else {
        Ok(false)
    }
}
#[inline(always)]
fn decode_span<'a>(
    doc: &'a [u8],
    has_ctrl_error: bool,
    has_backslash: bool,
    has_non_ascii: bool,
    open: usize,
    close: usize,
) -> Result<Cow<'a, str>, JsonParseError> {
    let (cs, raw) = (open + 1, &doc[open + 1..close]);
    check_span_ctrl(doc, cs, raw.len(), has_ctrl_error)?;
    if !has_backslash || find_backslash_swar(raw).is_none() {
        if !has_non_ascii {
            return Ok(Cow::Borrowed(unsafe { str::from_utf8_unchecked(raw) }));
        }
        return str::from_utf8(raw)
            .map(Cow::Borrowed)
            .map_err(|_| error_at_static(doc, cs, "Invalid UTF-8 in string"));
    }
    decode_string(raw, cs, doc).map(Cow::Owned)
}
#[cold]
#[inline(never)]
fn match_escaped_key_cold<'a>(
    doc: &'a [u8],
    has_ctrl: bool,
    has_non_ascii: bool,
    kp: usize,
    close: usize,
    choker: &KeyChoker,
) -> Result<Option<(usize, Cow<'a, str>)>, JsonParseError> {
    let cow = decode_span(doc, has_ctrl, true, has_non_ascii, kp, close)?;
    Ok(choker.match_bytes(cow.as_bytes()).map(|slot| (slot, cow)))
}
trait OndemandCursor<'a> {
    fn doc(&self) -> &'a [u8];
    fn cur_pos(&self) -> usize;
    fn advance_token(&mut self);
    fn next_quote_close(&mut self, open: usize) -> Result<usize, JsonParseError>;
    fn skip_container_end(&mut self, pos: usize) -> Option<usize>;
    fn container_mark(&self) -> usize;
    fn bail_container(
        &mut self,
        mark: usize,
        close_ch: u8,
        unterminated: &'static str,
        expected: &'static str,
    ) -> Result<(), JsonParseError>;
    fn has_ctrl_error(&self) -> bool;
    fn has_backslash(&self) -> bool;
    fn has_non_ascii(&self) -> bool;
    #[inline(always)]
    fn span_may_have_backslash(&self, _start: usize, _end: usize) -> bool {
        self.has_backslash()
    }
    #[inline(always)]
    fn err_s(&self, pos: usize, msg: &'static str) -> JsonParseError {
        error_at_static(self.doc(), pos, msg)
    }
    #[inline(always)]
    fn err_eof(&self, msg: &'static str) -> JsonParseError {
        error_at_static(self.doc(), self.doc().len(), msg)
    }
    #[inline(always)]
    fn skip_value_fast(&mut self) {
        let _ = self.nav_value();
    }
    #[inline(always)]
    fn nav_value(&mut self) -> usize {
        let (len, pos) = (self.doc().len(), self.cur_pos());
        if pos >= len {
            return len;
        }
        match self.doc()[pos] {
            b'"' => {
                self.advance_token();
                closing_quote_from_next(self.doc(), pos, self.cur_pos()).map_or(len, |c| c + 1)
            }
            b'{' | b'[' => self.skip_container_end(pos).unwrap_or(len),
            _ => {
                self.advance_token();
                trim_scalar_end(self.doc(), pos, self.cur_pos())
            }
        }
    }
    #[inline(always)]
    fn at(&self) -> Result<(usize, u8), JsonParseError> {
        let (pos, doc) = (self.cur_pos(), self.doc());
        if pos >= doc.len() {
            return Err(self.err_eof("Unexpected end of input"));
        }
        Ok((pos, unsafe { *doc.get_unchecked(pos) }))
    }
    #[inline(always)]
    fn skip_literal(&mut self, pos: usize, needle: &[u8]) -> Result<(), JsonParseError> {
        self.advance_token();
        let (doc, end_bound) = (self.doc(), self.cur_pos());
        check_literal_ws(doc, pos, end_bound, needle).map_err(|_| {
            error_at(
                doc,
                pos,
                format!("Unexpected character '{}'", doc[pos] as char),
            )
        })
    }
    #[inline(always)]
    fn decode_open_close(&self, open: usize, close: usize) -> Result<Cow<'a, str>, JsonParseError> {
        decode_span(
            self.doc(),
            self.has_ctrl_error(),
            self.has_backslash(),
            self.has_non_ascii(),
            open,
            close,
        )
    }
    #[inline(always)]
    fn expect_key_span(&mut self) -> Result<(usize, usize), JsonParseError> {
        let (kp, kb) = self.at()?;
        if kb != b'"' {
            return Err(self.err_s(kp, "Expected '\"'"));
        }
        Ok((kp, self.next_quote_close(kp)?))
    }
    #[inline(always)]
    fn expect_colon_after_key(&mut self) -> Result<usize, JsonParseError> {
        let (pos, doc) = (self.cur_pos(), self.doc());
        if pos >= doc.len() {
            return Err(self.err_eof("Unterminated object"));
        }
        if unsafe { *doc.get_unchecked(pos) } != b':' {
            return Err(self.err_s(pos, "Expected ',' or '}'"));
        }
        self.advance_token();
        Ok(pos)
    }
    #[inline(always)]
    fn expect_sep(
        &mut self,
        close_ch: u8,
        unterminated: &'static str,
        expected: &'static str,
    ) -> Result<bool, JsonParseError> {
        let (pos, doc) = (self.cur_pos(), self.doc());
        if pos >= doc.len() {
            return Err(self.err_eof(unterminated));
        }
        match unsafe { *doc.get_unchecked(pos) } {
            b',' => {
                self.advance_token();
                Ok(true)
            }
            b if b == close_ch => {
                self.advance_token();
                Ok(false)
            }
            _ => Err(self.err_s(pos, expected)),
        }
    }
    #[inline(always)]
    fn consume_if_unmoved<R>(
        &mut self,
        f: impl FnOnce(&mut Self) -> Result<R, JsonParseError>,
    ) -> Result<R, JsonParseError> {
        let vstart = self.container_mark();
        let res = f(self)?;
        if self.container_mark() == vstart {
            self.skip_value_fast();
        }
        Ok(res)
    }
    fn raw_str(&mut self) -> Result<&'a str, JsonParseError> {
        let (start, _) = self.at()?;
        let (end, doc) = (self.nav_value(), self.doc());
        if !self.has_non_ascii() {
            return Ok(unsafe { str::from_utf8_unchecked(&doc[start..end]) });
        }
        str::from_utf8(&doc[start..end]).map_err(|_| self.err_s(start, "Invalid UTF-8 in string"))
    }
    #[inline(always)]
    fn read_str(&mut self) -> Result<Option<Cow<'a, str>>, JsonParseError> {
        let (pos, b) = self.at()?;
        if b != b'"' {
            self.skip_value_fast();
            return Ok(None);
        }
        let close = self.next_quote_close(pos)?;
        self.decode_open_close(pos, close).map(Some)
    }
    fn read_bool(&mut self) -> Result<Option<bool>, JsonParseError> {
        let (pos, b) = self.at()?;
        match b {
            b't' | b'T' => self.skip_literal(pos, b"true").map(|()| Some(true)),
            b'f' | b'F' => self.skip_literal(pos, b"false").map(|()| Some(false)),
            _ => {
                self.skip_value_fast();
                Ok(None)
            }
        }
    }
    #[inline(always)]
    fn in_bmi(&self) -> bool {
        false
    }
    #[inline(always)]
    fn read_f64(&mut self) -> Result<Option<f64>, JsonParseError> {
        let (pos, b) = self.at()?;
        if b == b'-' || b.is_ascii_digit() {
            self.advance_token();
            parse_number_f64_bounded(self.doc(), pos, self.cur_pos(), self.in_bmi())
                .map(Some)
                .map_err(|e| self.err_s(pos, e))
        } else {
            self.skip_value_fast();
            Ok(None)
        }
    }
    #[inline(always)]
    fn read_number(&mut self) -> Result<Option<Number>, JsonParseError> {
        let (pos, b) = self.at()?;
        if b == b'-' || b.is_ascii_digit() {
            self.advance_token();
            parse_number_ptr_bounded(self.doc(), pos, self.cur_pos())
                .map(Some)
                .map_err(|e| self.err_s(pos, e))
        } else {
            self.skip_value_fast();
            Ok(None)
        }
    }
    #[inline(always)]
    fn read_u64(&mut self) -> Result<Option<u64>, JsonParseError> {
        let (pos, b) = self.at()?;
        if b.is_ascii_digit() {
            self.advance_token();
            let (doc, end) = (self.doc(), self.cur_pos());
            if let Some(v) = fast_uint_digits(doc, pos, end, 19) {
                return Ok(Some(v));
            }
            return parse_number_ptr_bounded(doc, pos, end)
                .map(|n| n.as_u64())
                .map_err(|e| self.err_s(pos, e));
        }
        if b == b'-' {
            self.advance_token();
            return parse_number_ptr_bounded(self.doc(), pos, self.cur_pos())
                .map(|n| n.as_u64())
                .map_err(|e| self.err_s(pos, e));
        }
        self.skip_value_fast();
        Ok(None)
    }
    #[inline(always)]
    fn read_i64(&mut self) -> Result<Option<i64>, JsonParseError> {
        let (pos, b) = self.at()?;
        if b.is_ascii_digit() {
            self.advance_token();
            let (doc, end) = (self.doc(), self.cur_pos());
            if let Some(v) = fast_uint_digits(doc, pos, end, 18) {
                return Ok(Some(v as i64));
            }
            return parse_number_ptr_bounded(doc, pos, end)
                .map(|n| n.as_i64())
                .map_err(|e| self.err_s(pos, e));
        }
        if b == b'-' {
            self.advance_token();
            let (doc, end) = (self.doc(), self.cur_pos());
            if let Some(v) = fast_uint_digits(doc, pos + 1, end, 18) {
                return Ok(Some(-(v as i64)));
            }
            return parse_number_ptr_bounded(doc, pos, end)
                .map(|n| n.as_i64())
                .map_err(|e| self.err_s(pos, e));
        }
        self.skip_value_fast();
        Ok(None)
    }
    #[inline(always)]
    fn open_container(
        &mut self,
        open: u8,
        close: u8,
        err: &'static str,
    ) -> Result<Option<usize>, JsonParseError> {
        let (pos, b) = self.at()?;
        if b != open {
            return Err(self.err_s(pos, err));
        }
        let mark = self.container_mark();
        self.advance_token();
        if self.cur_pos() < self.doc().len()
            && unsafe { *self.doc().get_unchecked(self.cur_pos()) } == close
        {
            self.advance_token();
            return Ok(None);
        }
        Ok(Some(mark))
    }
    #[inline(always)]
    fn object_open(&mut self) -> Result<Option<usize>, JsonParseError> {
        self.open_container(b'{', b'}', "Expected object")
    }
    #[inline(always)]
    fn array_open(&mut self) -> Result<Option<usize>, JsonParseError> {
        self.open_container(b'[', b']', "Expected array")
    }
    #[inline(always)]
    fn seek_next_matching_key(
        &mut self,
        target: &[u8],
        target_has_bs: bool,
    ) -> Result<bool, JsonParseError> {
        let (has_bs, has_ctrl) = (self.has_backslash(), self.has_ctrl_error());
        loop {
            let (kp, close) = self.expect_key_span()?;
            self.expect_colon_after_key()?;
            let (doc, cs) = (self.doc(), kp + 1);
            if key_matches_bytes(
                doc,
                unsafe { doc.get_unchecked(cs..close) },
                cs,
                target,
                target_has_bs,
                has_bs,
                has_ctrl,
            )? {
                return Ok(true);
            }
            self.skip_value_fast();
            if !self.expect_sep(b'}', "Unterminated object", "Expected ',' or '}'")? {
                return Ok(false);
            }
        }
    }
    #[cfg_attr(not(feature = "query"), allow(dead_code))]
    fn seek_object_key_forward(&mut self, key: &str) -> Result<bool, JsonParseError> {
        if self.object_open()?.is_none() {
            return Ok(false);
        }
        let target = key.as_bytes();
        self.seek_next_matching_key(target, target.contains(&b'\\'))
    }
    #[cfg_attr(not(feature = "query"), allow(dead_code))]
    fn seek_array_index_forward(
        &mut self,
        target_idx: usize,
    ) -> Result<(bool, usize), JsonParseError> {
        if self.array_open()?.is_none() {
            return Ok((false, 0));
        }
        let mut i = 0usize;
        loop {
            if i == target_idx {
                return Ok((true, i));
            }
            self.skip_value_fast();
            i += 1;
            if !self.expect_sep(b']', "Unterminated array", "Expected ',' or ']'")? {
                return Ok((false, i));
            }
        }
    }
    #[inline(always)]
    fn array_items(
        &mut self,
        mut f: impl FnMut(usize, &mut Self) -> Result<bool, JsonParseError>,
    ) -> Result<(), JsonParseError> {
        let Some(mark) = self.array_open()? else {
            return Ok(());
        };
        let mut i = 0usize;
        loop {
            if !self.consume_if_unmoved(|cur| f(i, cur))? {
                return self.bail_container(
                    mark,
                    b']',
                    "Unterminated array",
                    "Expected ',' or ']'",
                );
            }
            i += 1;
            if !self.expect_sep(b']', "Unterminated array", "Expected ',' or ']'")? {
                return Ok(());
            }
        }
    }
    #[inline(always)]
    fn object_entries_step(
        &mut self,
        mut f: impl FnMut(usize, usize, &mut Self) -> Result<bool, JsonParseError>,
    ) -> Result<(), JsonParseError> {
        let Some(mark) = self.object_open()? else {
            return Ok(());
        };
        loop {
            let (kp, close) = self.expect_key_span()?;
            if !f(kp, close, self)? {
                return self.bail_container(
                    mark,
                    b'}',
                    "Unterminated object",
                    "Expected ',' or '}'",
                );
            }
            if !self.expect_sep(b'}', "Unterminated object", "Expected ',' or '}'")? {
                return Ok(());
            }
        }
    }
    #[inline(always)]
    fn object_entries(
        &mut self,
        mut f: impl FnMut(Cow<'a, str>, &mut Self) -> Result<bool, JsonParseError>,
    ) -> Result<(), JsonParseError> {
        self.object_entries_step(|kp, close, cur| {
            let key = cur.decode_open_close(kp, close)?;
            cur.expect_colon_after_key()?;
            cur.consume_if_unmoved(|c2| f(key, c2))
        })
    }
    #[inline(always)]
    fn object_entries_choked(
        &mut self,
        choker: &KeyChoker,
        mut f: impl FnMut(usize, Cow<'a, str>, &mut Self) -> Result<bool, JsonParseError>,
    ) -> Result<(), JsonParseError> {
        let (clean_targets, has_bs, has_ctrl) = (
            choker.clean_targets,
            self.has_backslash(),
            self.has_ctrl_error(),
        );
        self.object_entries_step(|kp, close, cur| {
            cur.expect_colon_after_key()?;
            let (cs, doc) = (kp + 1, cur.doc());
            let len = close - cs;
            let matched = if clean_targets {
                if let Some(slot) = choker.match_in_doc(doc, cs, len) {
                    Some((
                        slot,
                        Cow::Borrowed(unsafe {
                            str::from_utf8_unchecked(doc.get_unchecked(cs..close))
                        }),
                    ))
                } else {
                    check_span_ctrl(doc, cs, len, has_ctrl)?;
                    if has_bs
                        && len > choker.min_len
                        && cur.span_may_have_backslash(cs, close)
                        && span_has_bs(doc, cs, len, true)
                    {
                        match_escaped_key_cold(
                            doc,
                            has_ctrl,
                            cur.has_non_ascii(),
                            kp,
                            close,
                            choker,
                        )?
                    } else {
                        None
                    }
                }
            } else if !has_bs || !span_has_bs(doc, cs, len, true) {
                check_span_ctrl(doc, cs, len, has_ctrl)?;
                let raw = unsafe { doc.get_unchecked(cs..close) };
                choker.match_bytes(raw).map(|slot| {
                    (
                        slot,
                        Cow::Borrowed(unsafe { str::from_utf8_unchecked(raw) }),
                    )
                })
            } else {
                match_escaped_key_cold(doc, has_ctrl, cur.has_non_ascii(), kp, close, choker)?
            };
            if let Some((slot, k)) = matched {
                cur.consume_if_unmoved(|c2| f(slot, k, c2))
            } else {
                cur.skip_value_fast();
                Ok(true)
            }
        })
    }
    fn to_compact_string(&mut self) -> Result<String, JsonParseError> {
        let raw = self.raw_str()?;
        #[cfg(feature = "dom")]
        {
            let arena = crate::parse(raw)?;
            Ok(crate::to_string(arena.root(), &arena))
        }
        #[cfg(not(feature = "dom"))]
        crate::pool::with_tls_scratch(|sc| {
            crate::tape::with_scratch_tape(raw, sc, |tape| tape.root().to_json_string())
        })
    }
}
/// Compact Stage-1 On-Demand cursor backed by token offsets and bitmasks.
pub struct Ondemand<'a> {
    doc: &'a [u8],
    index: CompactIndex,
    tok_idx: usize,
    depth: u32,
    root_end_tok: usize,
    lazy_mode: bool,
    trust_utf8: bool,
}
macro_rules! impl_od_init {
    ($sf:ident, $scf:ident, $ctor:ident) => {
        /// Scan `input` with Stage 1 using a fresh scratch buffer.
        pub fn new(input: &'a str) -> Result<Self, JsonParseError> {
            Self::from_scratch(input, &mut ParserScratch::$ctor(input.len()))
        }
        /// Return internal Stage-1 buffers to `scratch` for reuse.
        pub fn into_scratch(mut self, scratch: &mut ParserScratch) {
            self.$sf.clear();
            scratch.$scf = self.$sf;
        }
    };
}
impl<'a> Ondemand<'a> {
    impl_od_init!(index, index, for_tokens);
    /// Scan `input` with Stage 1 reusing `scratch`.
    pub fn from_scratch(
        input: &'a str,
        scratch: &mut ParserScratch,
    ) -> Result<Self, JsonParseError> {
        let doc = check_doc_len(input)?;
        json_scan::scan_compact_into(doc, &mut scratch.index);
        if scratch.index.end_in_string {
            return Err(error_at(doc, 0, "Unterminated string"));
        }
        Ok(Self {
            doc,
            index: core::mem::take(&mut scratch.index),
            tok_idx: 0,
            depth: 0,
            root_end_tok: 0,
            lazy_mode: false,
            trust_utf8: true,
        })
    }
    /// Scan raw byte slice `doc` (checking UTF-8 only on strings when non-ASCII bytes are present).
    pub fn from_bytes_scratch(
        doc: &'a [u8],
        scratch: &mut ParserScratch,
    ) -> Result<Self, JsonParseError> {
        check_doc_bytes(doc)?;
        json_scan::scan_compact_into(doc, &mut scratch.index);
        if scratch.index.end_in_string {
            return Err(error_at(doc, 0, "Unterminated string"));
        }
        Ok(Self {
            doc,
            index: core::mem::take(&mut scratch.index),
            tok_idx: 0,
            depth: 0,
            root_end_tok: 0,
            lazy_mode: false,
            trust_utf8: false,
        })
    }
    fn init_root(&mut self, lazy: bool) -> Result<(), JsonParseError> {
        if self.index.tokens.is_empty() {
            return Err(self.err_eof("Unexpected end of input"));
        }
        (self.tok_idx, self.depth, self.root_end_tok, self.lazy_mode) = (0, 0, 0, lazy);
        Ok(())
    }
    pub fn root(&mut self) -> Result<Value<'_, 'a>, JsonParseError> {
        self.init_root(false)?;
        self.skip_validate()?;
        (self.root_end_tok, self.tok_idx) = (self.tok_idx, 0);
        Ok(Value { cur: self })
    }
    pub fn root_lazy(&mut self) -> Result<Value<'_, 'a>, JsonParseError> {
        self.init_root(true)?;
        Ok(Value { cur: self })
    }
    pub fn finish(&mut self) -> Result<(), JsonParseError> {
        let end_tok = if self.lazy_mode {
            self.tok_idx
        } else {
            self.root_end_tok
        };
        if end_tok < self.index.tokens.len() {
            return Err(self.err_s(
                self.index.tokens[end_tok] as usize,
                "Unexpected content after JSON value",
            ));
        }
        Ok(())
    }
    /// Return the byte offset of the first string literal equal to each key in `keys`.
    pub fn first_string_positions(&self, keys: &[&str]) -> Vec<usize> {
        let choker = KeyChoker::new(keys);
        let mut out = vec![usize::MAX; keys.len()];
        let (total, mut found, mut scan_from) = (keys.len(), 0usize, 0usize);
        while found < total {
            let open = if scan_from == 0
                && !self.index.quote_words.is_empty()
                && (self.index.quote_words[0] & 1) != 0
            {
                0
            } else if let Some(q) = self.index.next_quote_after(scan_from.saturating_sub(1)) {
                q
            } else {
                break;
            };
            let Some(close) = self.index.next_quote_after(open) else {
                break;
            };
            scan_from = close + 1;
            let len = close - (open + 1);
            if choker.clean_targets && !self.span_may_have_backslash(open + 1, close) {
                if let Some(slot) = choker.match_in_doc(self.doc, open + 1, len)
                    && out[slot] == usize::MAX
                {
                    out[slot] = open;
                    found += 1;
                }
            } else if let Ok(text) = self.decode_open_close(open, close)
                && let Some(slot) = choker.match_bytes(text.as_bytes())
                && out[slot] == usize::MAX
            {
                out[slot] = open;
                found += 1;
            }
        }
        out
    }
    fn validate_string_span(&self, open: usize, close: usize) -> Result<(), JsonParseError> {
        let cs = open + 1;
        if self.index.has_ctrl_error
            && let Some(p) = self.index.span_first_ctrl(cs, close)
        {
            return Err(self.err_s(p, "Unescaped control character in string"));
        }
        if !self.index.span_has_backslash(cs, close) {
            if self.trust_utf8
                || !self.index.has_non_ascii
                || str::from_utf8(&self.doc[cs..close]).is_ok()
            {
                Ok(())
            } else {
                Err(self.err_s(cs, "Invalid UTF-8 in string"))
            }
        } else {
            scan_escapes(&self.doc[cs..close], cs, self.doc, false, |_| {})
        }
    }
    fn skip_validate(&mut self) -> Result<(), JsonParseError> {
        #[cfg(all(
            any(target_arch = "x86_64", target_arch = "x86"),
            target_feature = "sse2"
        ))]
        if crate::detect::bmi2_popcnt() {
            #[target_feature(enable = "bmi1,bmi2,lzcnt,popcnt")]
            unsafe fn run_bmi(od: &mut Ondemand<'_>) -> Result<(), JsonParseError> {
                od.skip_validate_core()
            }
            return unsafe { run_bmi(self) };
        }
        self.skip_validate_core()
    }
    #[inline(always)]
    fn skip_validate_core(&mut self) -> Result<(), JsonParseError> {
        let mut stack = [false; MAX_DEPTH as usize];
        let mut sp = 0usize;
        loop {
            let (pos, b) = self.at()?;
            match b {
                b'{' | b'[' => {
                    if self.depth + (sp as u32) >= MAX_DEPTH {
                        return Err(self.err_s(pos, "Nesting too deep"));
                    }
                    if b == b'{' {
                        if self.object_open()?.is_some() {
                            stack[sp] = true;
                            sp += 1;
                            let (kp, close) = self.expect_key_span()?;
                            self.validate_string_span(kp, close)?;
                            self.expect_colon_after_key()?;
                            continue;
                        }
                    } else if self.array_open()?.is_some() {
                        stack[sp] = false;
                        sp += 1;
                        continue;
                    }
                }
                b'"' => {
                    let close = self.next_quote_close(pos)?;
                    self.validate_string_span(pos, close)?;
                }
                b't' | b'T' => self.skip_literal(pos, b"true")?,
                b'f' | b'F' => self.skip_literal(pos, b"false")?,
                b'n' | b'N' => self.skip_literal(pos, b"null")?,
                b'-' | b'0'..=b'9' => {
                    self.advance_token();
                    let end_bound = self.cur_pos();
                    validate_number_ptr_bounded(self.doc, pos, end_bound)
                        .map_err(|e| self.err_s(pos, e))?;
                }
                _ => {
                    return Err(error_at(
                        self.doc,
                        pos,
                        format!("Unexpected character '{}'", b as char),
                    ));
                }
            }
            while sp > 0 {
                let is_obj = stack[sp - 1];
                let (close_ch, unterm, exp) = if is_obj {
                    (b'}', "Unterminated object", "Expected ',' or '}'")
                } else {
                    (b']', "Unterminated array", "Expected ',' or ']'")
                };
                if self.expect_sep(close_ch, unterm, exp)? {
                    if is_obj {
                        let (kp, close) = self.expect_key_span()?;
                        self.validate_string_span(kp, close)?;
                        self.expect_colon_after_key()?;
                    }
                    break;
                }
                sp -= 1;
            }
            if sp == 0 {
                return Ok(());
            }
        }
    }
}
impl<'a> OndemandCursor<'a> for Ondemand<'a> {
    crate::impl_methods!(
        #[inline(always)] fn doc(&self) -> &'a [u8] => self.doc;
        #[inline(always)] fn cur_pos(&self) -> usize => self.index.tokens.get(self.tok_idx).copied().map_or(self.doc.len(), |p| p as usize);
        #[inline(always)] fn advance_token(&mut self) => self.tok_idx += 1;
        #[inline(always)] fn container_mark(&self) -> usize => self.tok_idx;
        #[inline(always)] fn has_ctrl_error(&self) -> bool => self.index.has_ctrl_error;
        #[inline(always)] fn has_backslash(&self) -> bool => self.index.has_backslash;
        #[inline(always)] fn has_non_ascii(&self) -> bool => !self.trust_utf8 && self.index.has_non_ascii;
        #[inline(always)] fn span_may_have_backslash(&self, start: usize, end: usize) -> bool => self.index.span_has_backslash(start, end);
    );
    #[inline(always)]
    fn next_quote_close(&mut self, open: usize) -> Result<usize, JsonParseError> {
        self.tok_idx += 1;
        self.index
            .next_quote_after(open)
            .ok_or_else(|| self.err_s(open, "Unterminated string"))
    }
    #[inline(always)]
    fn skip_container_end(&mut self, _pos: usize) -> Option<usize> {
        if let Some((close_pos, next_tok)) = self.index.skip_container_span(self.tok_idx) {
            self.tok_idx = next_tok;
            Some(close_pos + 1)
        } else {
            self.tok_idx = self.index.tokens.len();
            None
        }
    }
    #[inline(always)]
    fn bail_container(
        &mut self,
        mark: usize,
        close_ch: u8,
        unterminated: &'static str,
        expected: &'static str,
    ) -> Result<(), JsonParseError> {
        if let Some((close_pos, next_tok)) = self.index.skip_container_span(mark)
            && self.doc[close_pos] == close_ch
        {
            self.tok_idx = next_tok;
            return Ok(());
        }
        while self.expect_sep(close_ch, unterminated, expected)? {
            self.skip_value_fast();
        }
        Ok(())
    }
}
macro_rules! impl_value_common {
    ($ty:ident, $cur_ty:ident) => {
        impl<'c, 'a> $ty<'c, 'a> {
            crate::impl_methods!(
                #[cfg_attr(not(feature = "query"), allow(dead_code))]
                #[inline(always)] pub(crate) fn into_inner(self) -> &'c mut $cur_ty<'a> => self.cur;
                #[cfg_attr(not(feature = "query"), allow(dead_code))]
                #[inline(always)] pub(crate) fn from_cur(cur: &'c mut $cur_ty<'a>) -> Self => Self { cur };
                #[cfg_attr(not(feature = "query"), allow(dead_code))]
                #[inline(always)] pub(crate) fn peek_byte(&self) -> Result<(usize, u8), JsonParseError> => self.cur.at();
                #[cfg_attr(not(feature = "query"), allow(dead_code))]
                pub(crate) fn seek_object_key_forward(&mut self, key: &str) -> Result<bool, JsonParseError> => self.cur.seek_object_key_forward(key);
                #[cfg_attr(not(feature = "query"), allow(dead_code))]
                pub(crate) fn seek_array_index_forward(&mut self, idx: usize) -> Result<(bool, usize), JsonParseError> => self.cur.seek_array_index_forward(idx);
                #[inline(always)] pub fn is_object(&mut self) -> Result<bool, JsonParseError> => Ok(self.cur.at()?.1 == b'{');
                #[inline(always)] pub fn is_array(&mut self) -> Result<bool, JsonParseError> => Ok(self.cur.at()?.1 == b'[');
                #[inline(always)] pub fn is_string(&mut self) -> Result<bool, JsonParseError> => Ok(self.cur.at()?.1 == b'"');
                pub fn raw(self) -> Result<&'a str, JsonParseError> => self.cur.raw_str();
                #[inline(always)] pub fn as_str(self) -> Result<Option<Cow<'a, str>>, JsonParseError> => self.cur.read_str();
                pub fn as_bool(self) -> Result<Option<bool>, JsonParseError> => self.cur.read_bool();
                #[inline(always)] pub fn as_number(self) -> Result<Option<Number>, JsonParseError> => self.cur.read_number();
                #[inline(always)] pub fn as_u64(self) -> Result<Option<u64>, JsonParseError> => self.cur.read_u64();
                /// Serialize the current subtree into compact JSON matching arena key order.
                pub fn to_compact_string(self) -> Result<String, JsonParseError> => self.cur.to_compact_string();
            );
            #[inline(always)]
            pub fn skip(self) -> Result<(), JsonParseError> {
                self.cur.skip_value_fast();
                Ok(())
            }
            /// Iterate over array items, passing `(index, value)` until the callback returns `false`.
            #[inline(always)]
            pub fn array_items<F: FnMut(usize, $ty<'_, 'a>) -> Result<bool, JsonParseError>>(
                self,
                mut f: F,
            ) -> Result<(), JsonParseError> {
                self.cur.array_items(|i, cur| f(i, $ty { cur }))
            }
            /// Iterate over decoded object `(key, value)` pairs until the callback returns `false`.
            #[inline(always)]
            pub fn object_entries<F: FnMut(Cow<'a, str>, $ty<'_, 'a>) -> Result<bool, JsonParseError>>(
                self,
                mut f: F,
            ) -> Result<(), JsonParseError> {
                self.cur.object_entries(|k, cur| f(k, $ty { cur }))
            }
        }
    };
}
/// View of one JSON value at an [`Ondemand`] cursor.
pub struct Value<'c, 'a> {
    cur: &'c mut Ondemand<'a>,
}
impl_value_common!(Value, Ondemand);
impl<'c, 'a> Value<'c, 'a> {
    /// Iterate over object entries matching `choker`, passing `(slot, key, value)`.
    #[inline(always)]
    pub fn object_entries_choked<
        F: FnMut(usize, Cow<'a, str>, Value<'_, 'a>) -> Result<bool, JsonParseError>,
    >(
        self,
        choker: &KeyChoker,
        mut f: F,
    ) -> Result<(), JsonParseError> {
        self.cur
            .object_entries_choked(choker, |s, k, cur| f(s, k, Value { cur }))
    }
    /// Find the last entry matching `key` in the current object and invoke `f` on its value.
    pub fn find_key<F: FnOnce(Value<'_, 'a>) -> Result<(), JsonParseError>>(
        self,
        key: &str,
        f: F,
    ) -> Result<bool, JsonParseError> {
        if self.cur.at()?.1 != b'{' {
            self.cur.skip_value_fast();
            return Ok(false);
        }
        if self.cur.object_open()?.is_none() {
            return Ok(false);
        }
        let target = key.as_bytes();
        let target_has_bs = target.contains(&b'\\');
        let mut found_tok = None;
        while self.cur.seek_next_matching_key(target, target_has_bs)? {
            found_tok = Some(self.cur.tok_idx);
            self.cur.skip_value_fast();
            if !self
                .cur
                .expect_sep(b'}', "Unterminated object", "Expected ',' or '}'")?
            {
                break;
            }
        }
        let end_tok = self.cur.tok_idx;
        if let Some(vtok) = found_tok {
            self.cur.tok_idx = vtok;
            f(Value {
                cur: &mut *self.cur,
            })?;
            self.cur.tok_idx = end_tok;
            Ok(true)
        } else {
            Ok(false)
        }
    }
}
/// Streaming Stage-1 On-Demand cursor backed by compact 64-byte structural bitmasks.
pub struct LazyOndemand<'a> {
    doc: &'a [u8],
    bm: SlimBitmasks,
    cur_pos: usize,
    cur_word_idx: usize,
    cur_word: u64,
    in_bmi: bool,
}
impl<'a> LazyOndemand<'a> {
    impl_od_init!(bm, slim_bitmasks, for_slim);
    /// Scan raw UTF-8 `bytes` into [`SlimBitmasks`] with fused Stage-1 SIMD UTF-8 validation.
    pub fn from_bytes(bytes: &'a [u8]) -> Result<Self, JsonParseError> {
        Self::from_bytes_scratch(bytes, &mut ParserScratch::for_slim(bytes.len()))
    }
    /// Scan raw UTF-8 `bytes` into [`SlimBitmasks`] with fused Stage-1 SIMD UTF-8 validation reusing `scratch`.
    pub fn from_bytes_scratch(
        doc: &'a [u8],
        scratch: &mut ParserScratch,
    ) -> Result<Self, JsonParseError> {
        check_doc_bytes(doc)?;
        if doc.len() >= 4 * 1024 * 1024 {
            json_scan::scan_slim_bitmasks_par_min(doc, &mut scratch.slim_bitmasks, 4 * 1024 * 1024);
        } else {
            json_scan::scan_slim_bitmasks_bytes_into(doc, &mut scratch.slim_bitmasks);
        }
        if scratch.slim_bitmasks.end_in_string {
            return Err(error_at(doc, 0, "Unterminated string"));
        }
        scratch.slim_bitmasks.ensure_utf8_valid(doc)?;
        let mut me = Self {
            doc,
            bm: core::mem::take(&mut scratch.slim_bitmasks),
            cur_pos: doc.len(),
            cur_word_idx: 0,
            cur_word: 0,
            in_bmi: false,
        };
        me.scan_tokens_from(0);
        Ok(me)
    }
    /// Scan `input` into [`SlimBitmasks`] reusing `scratch`.
    pub fn from_scratch(
        input: &'a str,
        scratch: &mut ParserScratch,
    ) -> Result<Self, JsonParseError> {
        let doc = check_doc_len(input)?;
        if doc.len() >= 4 * 1024 * 1024 {
            json_scan::scan_slim_bitmasks_par_min(doc, &mut scratch.slim_bitmasks, 4 * 1024 * 1024);
        } else {
            json_scan::scan_slim_bitmasks_into(doc, &mut scratch.slim_bitmasks);
        }
        if scratch.slim_bitmasks.end_in_string {
            return Err(error_at(doc, 0, "Unterminated string"));
        }
        let mut me = Self {
            doc,
            bm: core::mem::take(&mut scratch.slim_bitmasks),
            cur_pos: doc.len(),
            cur_word_idx: 0,
            cur_word: 0,
            in_bmi: false,
        };
        me.scan_tokens_from(0);
        Ok(me)
    }
    #[inline]
    fn scan_tokens_from(&mut self, start_wi: usize) {
        for wi in start_wi..self.bm.num_blocks {
            let w = unsafe { *self.bm.tokens.get_unchecked(wi) };
            if w != 0 {
                (self.cur_word_idx, self.cur_word, self.cur_pos) = (
                    wi,
                    w & w.wrapping_sub(1),
                    (wi << 6) + w.trailing_zeros() as usize,
                );
                return;
            }
        }
        (self.cur_word, self.cur_pos) = (0, self.doc.len());
    }
    crate::impl_methods!(
        #[cfg_attr(not(feature = "query"), allow(dead_code))]
        #[inline] pub(crate) fn save_cursor(&self) -> (usize, usize, u64) => (self.cur_pos, self.cur_word_idx, self.cur_word);
        #[cfg_attr(not(feature = "query"), allow(dead_code))]
        #[inline] pub(crate) fn restore_cursor(&mut self, s: (usize, usize, u64)) => (self.cur_pos, self.cur_word_idx, self.cur_word) = s;
    );
    /// Return a [`LazyValue`] positioned at the root JSON value.
    pub fn root(&mut self) -> Result<LazyValue<'_, 'a>, JsonParseError> {
        if self.cur_pos >= self.doc.len() {
            return Err(error_at_static(
                self.doc,
                self.doc.len(),
                "Unexpected end of input",
            ));
        }
        Ok(LazyValue { cur: self })
    }
    /// Verify no structural token remains after the root value.
    pub fn finish(&mut self) -> Result<(), JsonParseError> {
        if self.cur_pos < self.doc.len() {
            return Err(self.err_s(self.cur_pos, "Unexpected content after JSON value"));
        }
        Ok(())
    }
    #[inline(always)]
    fn advance_next(&mut self) {
        if self.cur_word != 0 {
            let tz = self.cur_word.trailing_zeros() as usize;
            self.cur_word &= self.cur_word.wrapping_sub(1);
            self.cur_pos = (self.cur_word_idx << 6) + tz;
            return;
        }
        let wi = self.cur_word_idx + 1;
        if wi < self.bm.num_blocks {
            let w = unsafe { *self.bm.tokens.get_unchecked(wi) };
            if w != 0 {
                (self.cur_word_idx, self.cur_word, self.cur_pos) = (
                    wi,
                    w & w.wrapping_sub(1),
                    (wi << 6) + w.trailing_zeros() as usize,
                );
                return;
            }
            self.scan_tokens_from_cold(wi + 1);
        } else {
            (self.cur_word, self.cur_pos) = (0, self.doc.len());
        }
    }
    #[cold]
    #[inline(never)]
    fn scan_tokens_from_cold(&mut self, start_wi: usize) {
        self.scan_tokens_from(start_wi);
    }
    #[inline(always)]
    fn matching_close_byte_fast(&self, pos: usize) -> Option<usize> {
        let start = pos + 1;
        let wi = start >> 6;
        if wi < self.bm.num_blocks {
            let lo = !0u64 << (start & 63);
            let o = unsafe { *self.bm.open.get_unchecked(wi) } & lo;
            let c = unsafe { *self.bm.close.get_unchecked(wi) } & lo;
            if c != 0 && c.trailing_zeros() < o.trailing_zeros() {
                return Some((wi << 6) + c.trailing_zeros() as usize);
            }
            if (o | c) == 0 && wi + 1 < self.bm.num_blocks {
                let o1 = unsafe { *self.bm.open.get_unchecked(wi + 1) };
                let c1 = unsafe { *self.bm.close.get_unchecked(wi + 1) };
                if c1 != 0 && c1.trailing_zeros() < o1.trailing_zeros() {
                    return Some(((wi + 1) << 6) + c1.trailing_zeros() as usize);
                }
            }
        }
        self.bm.matching_close_byte(pos)
    }
    #[inline(always)]
    fn seek_after(&mut self, byte_pos: usize) {
        let target = byte_pos + 1;
        if target >= self.doc.len() {
            (self.cur_word, self.cur_pos) = (0, self.doc.len());
            return;
        }
        let w_idx = target >> 6;
        if w_idx == self.cur_word_idx {
            self.cur_word &= !0u64 << (target & 63);
            self.advance_next();
        } else if w_idx < self.bm.num_blocks {
            self.cur_word_idx = w_idx;
            self.cur_word =
                unsafe { *self.bm.tokens.get_unchecked(w_idx) } & (!0u64 << (target & 63));
            self.advance_next();
        } else {
            (self.cur_word, self.cur_pos) = (0, self.doc.len());
        }
    }
}
impl<'a> OndemandCursor<'a> for LazyOndemand<'a> {
    crate::impl_methods!(
        #[inline(always)] fn doc(&self) -> &'a [u8] => self.doc;
        #[inline(always)] fn cur_pos(&self) -> usize => self.cur_pos;
        #[inline(always)] fn in_bmi(&self) -> bool => self.in_bmi;
        #[inline(always)] fn advance_token(&mut self) => self.advance_next();
        #[inline(always)] fn container_mark(&self) -> usize => self.cur_pos;
        #[inline(always)] fn has_ctrl_error(&self) -> bool => self.bm.has_ctrl_error;
        #[inline(always)] fn has_backslash(&self) -> bool => self.bm.has_backslash;
        #[inline(always)] fn has_non_ascii(&self) -> bool => false;
        #[inline(always)] fn span_may_have_backslash(&self, start: usize, end: usize) -> bool => self.bm.span_may_have_backslash(start, end);
    );
    #[inline(always)]
    fn next_quote_close(&mut self, open: usize) -> Result<usize, JsonParseError> {
        self.advance_next();
        closing_quote_from_next(self.doc, open, self.cur_pos)
    }
    #[inline(always)]
    fn skip_value_fast(&mut self) {
        if self.cur_pos >= self.doc.len() {
            return;
        }
        let pos = self.cur_pos;
        match unsafe { *self.doc.get_unchecked(pos) } {
            b'{' | b'[' => {
                self.skip_container_end(pos);
            }
            _ => self.advance_next(),
        }
    }
    #[inline(always)]
    fn skip_container_end(&mut self, pos: usize) -> Option<usize> {
        if let Some(c) = self.matching_close_byte_fast(pos) {
            self.seek_after(c);
            Some(c + 1)
        } else {
            (self.cur_word, self.cur_pos) = (0, self.doc.len());
            None
        }
    }
    #[inline(always)]
    fn bail_container(
        &mut self,
        open_pos: usize,
        close_ch: u8,
        unterminated: &'static str,
        expected: &'static str,
    ) -> Result<(), JsonParseError> {
        if self.cur_pos >= self.doc.len() {
            return Err(self.err_s(open_pos, unterminated));
        }
        let sep = unsafe { *self.doc.get_unchecked(self.cur_pos) };
        if sep == close_ch {
            self.advance_next();
            return Ok(());
        }
        if sep != b',' {
            return Err(self.err_s(self.cur_pos, expected));
        }
        let close_pos = self
            .matching_close_byte_fast(self.cur_pos)
            .ok_or_else(|| self.err_s(open_pos, unterminated))?;
        self.seek_after(close_pos);
        Ok(())
    }
}
/// View of one JSON value at a [`LazyOndemand`] cursor.
pub struct LazyValue<'c, 'a> {
    cur: &'c mut LazyOndemand<'a>,
}
impl_value_common!(LazyValue, LazyOndemand);
impl<'c, 'a> LazyValue<'c, 'a> {
    crate::impl_methods!(
        #[inline(always)] pub fn as_i64(self) -> Result<Option<i64>, JsonParseError> => self.cur.read_i64();
        #[inline(always)] pub fn as_f64(self) -> Result<Option<f64>, JsonParseError> => self.cur.read_f64();
    );
    /// Iterate over object entries matching `choker`, passing `(slot, key, value)`.
    #[inline(always)]
    pub fn object_entries_choked<
        F: FnMut(usize, Cow<'a, str>, LazyValue<'_, 'a>) -> Result<bool, JsonParseError>,
    >(
        self,
        choker: &KeyChoker,
        mut f: F,
    ) -> Result<(), JsonParseError> {
        #[cfg(target_arch = "x86_64")]
        if !self.cur.in_bmi && crate::detect::bmi2_popcnt() {
            #[target_feature(enable = "bmi1,bmi2,lzcnt,popcnt")]
            unsafe fn bmi<
                'c,
                'a,
                F: FnMut(usize, Cow<'a, str>, LazyValue<'_, 'a>) -> Result<bool, JsonParseError>,
            >(
                cur: &'c mut LazyOndemand<'a>,
                choker: &KeyChoker,
                mut f: F,
            ) -> Result<(), JsonParseError> {
                cur.in_bmi = true;
                let res = cur.object_entries_choked(choker, |s, k, cur| f(s, k, LazyValue { cur }));
                cur.in_bmi = false;
                res
            }
            return unsafe { bmi(self.cur, choker, f) };
        }
        self.cur
            .object_entries_choked(choker, |s, k, cur| f(s, k, LazyValue { cur }))
    }
    /// Inline variant of [`Self::object_entries_choked`] for callers already running inside a
    /// `bmi1,bmi2,lzcnt,popcnt` target-feature region (avoids per-object CPUID dispatch).
    #[cfg_attr(not(feature = "venturi"), allow(dead_code))]
    #[inline(always)]
    pub(crate) fn object_entries_choked_inline<
        F: FnMut(usize, Cow<'a, str>, LazyValue<'_, 'a>) -> Result<bool, JsonParseError>,
    >(
        self,
        choker: &KeyChoker,
        mut f: F,
    ) -> Result<(), JsonParseError> {
        self.cur
            .object_entries_choked(choker, |s, k, cur| f(s, k, LazyValue { cur }))
    }
    #[inline(always)]
    pub fn find_field_with<R, F: FnOnce(LazyValue<'_, 'a>) -> Result<R, JsonParseError>>(
        self,
        key: &str,
        f: F,
    ) -> Result<Option<R>, JsonParseError> {
        #[inline(always)]
        fn inner<'c, 'a, R, F: FnOnce(LazyValue<'_, 'a>) -> Result<R, JsonParseError>>(
            cur: &'c mut LazyOndemand<'a>,
            key: &str,
            f: F,
        ) -> Result<Option<R>, JsonParseError> {
            let Some(open_pos) = cur.object_open()? else {
                return Ok(None);
            };
            let target = key.as_bytes();
            if !cur.seek_next_matching_key(target, target.contains(&b'\\'))? {
                return Ok(None);
            }
            let mark = cur.container_mark();
            let res = f(LazyValue { cur })?;
            if cur.container_mark() == mark {
                cur.skip_value_fast();
            }
            cur.bail_container(open_pos, b'}', "Unterminated object", "Expected ',' or '}'")?;
            Ok(Some(res))
        }
        #[cfg(target_arch = "x86_64")]
        if !self.cur.in_bmi && crate::detect::bmi2_popcnt() {
            #[target_feature(enable = "bmi1,bmi2,lzcnt,popcnt")]
            unsafe fn bmi<'c, 'a, R, F: FnOnce(LazyValue<'_, 'a>) -> Result<R, JsonParseError>>(
                cur: &'c mut LazyOndemand<'a>,
                key: &str,
                f: F,
            ) -> Result<Option<R>, JsonParseError> {
                cur.in_bmi = true;
                let res = inner(cur, key, f);
                cur.in_bmi = false;
                res
            }
            return unsafe { bmi(self.cur, key, f) };
        }
        inner(self.cur, key, f)
    }
    pub fn object_values<F: FnMut(LazyValue<'_, 'a>) -> Result<bool, JsonParseError>>(
        self,
        mut f: F,
    ) -> Result<(), JsonParseError> {
        let has_ctrl = self.cur.has_ctrl_error();
        self.cur.object_entries_step(|kp, close, cur| {
            check_span_ctrl(cur.doc, kp + 1, close - (kp + 1), has_ctrl)?;
            cur.expect_colon_after_key()?;
            cur.consume_if_unmoved(|c2| f(LazyValue { cur: c2 }))
        })
    }
}
#[inline(always)]
fn run_lazy_window_core<'a, const CHECK_UTF8: bool, const BMI2: bool, F>(
    win_bytes: &'a [u8],
    scratch: &mut ParserScratch,
    on_doc: &mut F,
) -> Result<bool, JsonParseError>
where
    F: FnMut(LazyValue<'_, 'a>) -> Result<bool, JsonParseError>,
{
    crate::index_parser::check_doc_bytes(win_bytes)?;
    if CHECK_UTF8 {
        json_scan::scan_slim_bitmasks_bytes_into(win_bytes, &mut scratch.slim_bitmasks);
        if scratch.slim_bitmasks.end_in_string {
            return Err(error_at(win_bytes, 0, "Unterminated string"));
        }
        let _ = scratch.slim_bitmasks.ensure_utf8_valid(win_bytes)?;
    } else {
        json_scan::scan_slim_bitmasks_into(win_bytes, &mut scratch.slim_bitmasks);
        if scratch.slim_bitmasks.end_in_string {
            return Err(error_at(win_bytes, 0, "Unterminated string"));
        }
    }
    let mut od = LazyOndemand {
        doc: win_bytes,
        bm: core::mem::take(&mut scratch.slim_bitmasks),
        cur_pos: win_bytes.len(),
        cur_word_idx: 0,
        cur_word: 0,
        in_bmi: BMI2,
    };
    od.scan_tokens_from(0);
    let mut res: Result<bool, JsonParseError> = Ok(true);
    while od.cur_pos < win_bytes.len() {
        let mark = od.cur_pos;
        match on_doc(LazyValue { cur: &mut od }) {
            Ok(true) => {}
            Ok(false) => {
                res = Ok(false);
                break;
            }
            Err(e) => {
                res = Err(e);
                break;
            }
        }
        if od.cur_pos == mark {
            let b = unsafe { *win_bytes.get_unchecked(mark) };
            if matches!(b, b'{' | b'[') {
                if od.skip_container_end(mark).is_none() {
                    res = Err(error_at_static(
                        win_bytes,
                        mark,
                        if b == b'{' {
                            "Unterminated object"
                        } else {
                            "Unterminated array"
                        },
                    ));
                    break;
                }
            } else {
                od.skip_value_fast();
            }
        }
    }
    od.into_scratch(scratch);
    res
}
#[inline(always)]
fn for_each_ndjson_lazy_batch_core<'a, const CHECK_UTF8: bool, const BMI2: bool, F>(
    bytes: &'a [u8],
    scratch: &mut ParserScratch,
    mut on_doc: F,
) -> Result<(), JsonParseError>
where
    F: FnMut(LazyValue<'_, 'a>) -> Result<bool, JsonParseError>,
{
    crate::tape::for_each_ndjson_window_bytes(bytes, 16 * 1024, |window| {
        run_lazy_window_core::<CHECK_UTF8, BMI2, F>(window, scratch, &mut on_doc)
    })
}
/// Stream all NDJSON documents in `input` using batched Stage-1 [`SlimBitmasks`] scanning
/// (~16 KiB cache-resident windows) and zero-allocation [`LazyOndemand`] traversal.
pub fn for_each_ndjson_lazy_batch<'a, F>(
    input: &'a str,
    scratch: &mut ParserScratch,
    on_doc: F,
) -> Result<(), JsonParseError>
where
    F: FnMut(LazyValue<'_, 'a>) -> Result<bool, JsonParseError>,
{
    #[cfg(target_arch = "x86_64")]
    if crate::detect::bmi2_popcnt() {
        #[target_feature(enable = "bmi1,bmi2,lzcnt,popcnt")]
        unsafe fn bmi<'a, F: FnMut(LazyValue<'_, 'a>) -> Result<bool, JsonParseError>>(
            bytes: &'a [u8],
            scratch: &mut ParserScratch,
            on_doc: F,
        ) -> Result<(), JsonParseError> {
            for_each_ndjson_lazy_batch_core::<false, true, F>(bytes, scratch, on_doc)
        }
        return unsafe { bmi(input.as_bytes(), scratch, on_doc) };
    }
    for_each_ndjson_lazy_batch_core::<false, false, F>(input.as_bytes(), scratch, on_doc)
}
/// Stream all NDJSON documents in raw UTF-8 `bytes` using batched Stage-1 [`SlimBitmasks`]
/// scanning with fused SIMD UTF-8 validation per ~16 KiB cache-resident window.
pub fn for_each_ndjson_lazy_batch_bytes<'a, F>(
    bytes: &'a [u8],
    scratch: &mut ParserScratch,
    on_doc: F,
) -> Result<(), JsonParseError>
where
    F: FnMut(LazyValue<'_, 'a>) -> Result<bool, JsonParseError>,
{
    #[cfg(target_arch = "x86_64")]
    if crate::detect::bmi2_popcnt() {
        #[target_feature(enable = "bmi1,bmi2,lzcnt,popcnt")]
        unsafe fn bmi<'a, F: FnMut(LazyValue<'_, 'a>) -> Result<bool, JsonParseError>>(
            bytes: &'a [u8],
            scratch: &mut ParserScratch,
            on_doc: F,
        ) -> Result<(), JsonParseError> {
            for_each_ndjson_lazy_batch_core::<true, true, F>(bytes, scratch, on_doc)
        }
        return unsafe { bmi(bytes, scratch, on_doc) };
    }
    for_each_ndjson_lazy_batch_core::<true, false, F>(bytes, scratch, on_doc)
}
/// Parallel NDJSON streaming via [`crate::pool::global_pool`] over newline-aligned chunks and [`LazyOndemand`].
pub fn for_each_ndjson_lazy_batch_par<F>(input: &str, on_doc: F) -> Result<(), JsonParseError>
where
    F: Fn(usize, LazyValue<'_, '_>) -> Result<bool, JsonParseError> + Sync,
{
    if input.is_empty() {
        return Ok(());
    }
    let Some(chunks) = crate::index_parser::par_ndjson_chunks(input, 65_536) else {
        let mut scratch = ParserScratch::new();
        return for_each_ndjson_lazy_batch(input, &mut scratch, |v| on_doc(0, v));
    };
    let results = crate::pool::global_pool().par_map_indexed(
        chunks.len(),
        2,
        &|cidx, scratch: &mut ParserScratch| {
            for_each_ndjson_lazy_batch(chunks[cidx], scratch, |v| on_doc(cidx, v))
        },
    );
    for r in results {
        r?;
    }
    Ok(())
}
#[cfg_attr(not(feature = "venturi"), allow(dead_code))]
pub(crate) fn for_each_lazy_root_in_slice<'a, F>(
    input: &'a str,
    scratch: &mut ParserScratch,
    mut on_doc: F,
) -> Result<(), JsonParseError>
where
    F: FnMut(LazyValue<'_, 'a>) -> Result<bool, JsonParseError>,
{
    #[cfg(target_arch = "x86_64")]
    if crate::detect::bmi2_popcnt() {
        #[target_feature(enable = "bmi1,bmi2,lzcnt,popcnt")]
        unsafe fn bmi<'a, F: FnMut(LazyValue<'_, 'a>) -> Result<bool, JsonParseError>>(
            bytes: &'a [u8],
            scratch: &mut ParserScratch,
            on_doc: &mut F,
        ) -> Result<(), JsonParseError> {
            let _ = run_lazy_window_core::<false, true, F>(bytes, scratch, on_doc)?;
            Ok(())
        }
        return unsafe { bmi(input.as_bytes(), scratch, &mut on_doc) };
    }
    let _ = run_lazy_window_core::<false, false, F>(input.as_bytes(), scratch, &mut on_doc)?;
    Ok(())
}
#[cfg(test)]
mod tests;
