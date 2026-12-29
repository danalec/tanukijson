// SPDX-License-Identifier: AGPL-3.0-only

//! Pull-style `*const u32` Stage-1 On-Demand cursor (`TokenOndemand`) (`#![no_std] + alloc` and `std`).
//!
//! Operates directly over [`CompactIndex`] 32-bit token offsets produced by
//! [`crate::scan_tokens_only_into`] (`s1_tok`), avoiding per-token 64-bit bitmask decoding,
//! nested callback closures, and per-string heap allocations (`as_str_in` / [`StringSpan`]).
use crate::index_parser::{
    ParserScratch, check_doc_len, decode_string, error_at, error_at_static, find_backslash_swar,
    find_ctrl_swar,
};
use crate::json_scan::{self, CompactIndex, span_may_have_backslash};
use crate::numparse::{
    parse_number_f64_bounded, parse_number_f64_cold, parse_number_f64_fast,
    parse_number_ptr_bounded, parse_number_ptr_bounded_in,
};
use crate::ondemand::fast_uint_digits;
use crate::parser::JsonParseError;
use crate::tape::{check_literal_ws, closing_quote_from_next, unescape_span};
use alloc::{borrow::Cow, format, string::String, vec::Vec};
use core::str;

/// Zero-copy or scratch-unescaped string slice produced by [`TokenOndemand`].
#[allow(dead_code)]
pub(crate) enum DecodedStr<'a, 'b> {
    Borrowed(&'a str),
    Unescaped(&'b str),
}

#[cold]
#[inline(never)]
fn cold_err_static(doc: &[u8], pos: usize, msg: &'static str) -> JsonParseError {
    error_at_static(doc, pos, msg)
}

#[cold]
#[inline(never)]
fn cold_err_unexpected(doc: &[u8], pos: usize, what: &'static str, b: u8) -> JsonParseError {
    error_at(doc, pos, format!("Expected {what}, found '{}'", b as char))
}

#[cold]
#[inline(never)]
fn cold_field_not_found(
    doc: &[u8],
    doc_len: usize,
    start_tp: *const u32,
    start_te: *const u32,
) -> JsonParseError {
    let fallback_pos = if start_tp < start_te {
        unsafe { *start_tp as usize }
    } else {
        doc_len
    };
    error_at_static(doc, fallback_pos, "Field not found")
}

#[derive(Clone, Copy)]
enum StaticTokErr {
    UntermObj,
    ExpectedCommaOrBrace,
    ExpectedQuote,
    ExpectedValue,
    CtrlInString,
}

#[derive(Clone, Copy)]
enum TokErr {
    Static { pos: u32, kind: StaticTokErr },
    EscapedKey { kp: u32, colon_pos: u32 },
    SlowKey { kp: u32, colon_pos: u32 },
}

const _: () = assert!(core::mem::size_of::<Result<bool, TokErr>>() <= 16);

#[cold]
#[inline(never)]
fn tok_err_to_parse(
    cur: &mut TokenOndemand<'_, '_>,
    err: TokErr,
    target: &[u8],
    target_clean: bool,
) -> JsonParseError {
    match err {
        TokErr::Static { pos, kind } => {
            let msg = match kind {
                StaticTokErr::UntermObj => "Unterminated object",
                StaticTokErr::ExpectedCommaOrBrace => "Expected ',' or '}'",
                StaticTokErr::ExpectedQuote => "Expected '\"'",
                StaticTokErr::ExpectedValue => "Expected value",
                StaticTokErr::CtrlInString => "Unescaped control character in string",
            };
            error_at_static(cur.doc, pos as usize, msg)
        }
        TokErr::EscapedKey { kp, colon_pos } => {
            match match_escaped_token_key(cur, kp as usize, colon_pos as usize, target) {
                Err(e) => e,
                Ok(_) => error_at_static(cur.doc, kp as usize, "Invalid escape sequence"),
            }
        }
        TokErr::SlowKey { kp, colon_pos } => {
            match match_key_slow_token(cur, kp as usize, colon_pos as usize, target, target_clean) {
                Err(e) => e,
                Ok(_) => error_at_static(cur.doc, kp as usize, "Expected '\"'"),
            }
        }
    }
}

#[inline(always)]
const fn is_clean_target(target: &[u8]) -> bool {
    let mut i = 0usize;
    while i < target.len() {
        let c = target[i];
        if c == b'\\' || c < 0x20 {
            return false;
        }
        i += 1;
    }
    true
}

#[inline(always)]
pub(crate) unsafe fn match_key_bytes_fast(q: *const u8, target: &[u8]) -> bool {
    let n = target.len();
    let tp = target.as_ptr();
    unsafe {
        match n {
            0 => true,
            1 => *q == *tp,
            2 => (q as *const u16).read_unaligned() == (tp as *const u16).read_unaligned(),
            3 => {
                (((q as *const u16).read_unaligned() ^ (tp as *const u16).read_unaligned())
                    | u16::from(*q.add(2) ^ *tp.add(2)))
                    == 0
            }
            4 => (q as *const u32).read_unaligned() == (tp as *const u32).read_unaligned(),
            5..=7 => {
                (((q as *const u32).read_unaligned() ^ (tp as *const u32).read_unaligned())
                    | ((q.add(n - 4) as *const u32).read_unaligned()
                        ^ (tp.add(n - 4) as *const u32).read_unaligned()))
                    == 0
            }
            8 => (q as *const u64).read_unaligned() == (tp as *const u64).read_unaligned(),
            9..=16 => {
                (((q as *const u64).read_unaligned() ^ (tp as *const u64).read_unaligned())
                    | ((q.add(n - 8) as *const u64).read_unaligned()
                        ^ (tp.add(n - 8) as *const u64).read_unaligned()))
                    == 0
            }
            _ => core::slice::from_raw_parts(q, n) == target,
        }
    }
}

/// Match `"` + `target` + `"` starting at `p`.
///
/// # Safety
/// Caller must ensure `p..p.add(target.len() + 2)` is within `cur.doc`.
#[inline(always)]
unsafe fn match_quoted_key_fast(p: *const u8, target: &[u8]) -> bool {
    let n = target.len();
    unsafe {
        match n {
            0 => (p as *const u16).read_unaligned().to_le() == u16::from_le_bytes(*b"\"\""),
            1 => {
                (p as *const u16).read_unaligned().to_le()
                    == u16::from_le_bytes([b'"', *target.get_unchecked(0)])
                    && *p.add(2) == b'"'
            }
            2 => {
                let want = u32::from_le_bytes([
                    b'"',
                    *target.get_unchecked(0),
                    *target.get_unchecked(1),
                    b'"',
                ]);
                (p as *const u32).read_unaligned().to_le() == want
            }
            3..=5 => {
                let head = u32::from_le_bytes([
                    b'"',
                    *target.get_unchecked(0),
                    *target.get_unchecked(1),
                    *target.get_unchecked(2),
                ]);
                let tail = u32::from_le_bytes([
                    *target.get_unchecked(n - 3),
                    *target.get_unchecked(n - 2),
                    *target.get_unchecked(n - 1),
                    b'"',
                ]);
                (((p as *const u32).read_unaligned().to_le() ^ head)
                    | ((p.add(n - 2) as *const u32).read_unaligned().to_le() ^ tail))
                    == 0
            }
            6 => {
                let want = u64::from_le_bytes([
                    b'"',
                    *target.get_unchecked(0),
                    *target.get_unchecked(1),
                    *target.get_unchecked(2),
                    *target.get_unchecked(3),
                    *target.get_unchecked(4),
                    *target.get_unchecked(5),
                    b'"',
                ]);
                (p as *const u64).read_unaligned().to_le() == want
            }
            7..=14 => {
                let head = u64::from_le_bytes([
                    b'"',
                    *target.get_unchecked(0),
                    *target.get_unchecked(1),
                    *target.get_unchecked(2),
                    *target.get_unchecked(3),
                    *target.get_unchecked(4),
                    *target.get_unchecked(5),
                    *target.get_unchecked(6),
                ]);
                let tail = u64::from_le_bytes([
                    *target.get_unchecked(n - 7),
                    *target.get_unchecked(n - 6),
                    *target.get_unchecked(n - 5),
                    *target.get_unchecked(n - 4),
                    *target.get_unchecked(n - 3),
                    *target.get_unchecked(n - 2),
                    *target.get_unchecked(n - 1),
                    b'"',
                ]);
                (((p as *const u64).read_unaligned().to_le() ^ head)
                    | ((p.add(n - 6) as *const u64).read_unaligned().to_le() ^ tail))
                    == 0
            }
            _ => *p == b'"' && *p.add(1 + n) == b'"' && match_key_bytes_fast(p.add(1), target),
        }
    }
}

/// Byte offset span (`[open + 1 .. close]`) of an unvalidated JSON string literal.
///
/// Returned by [`TokenValue::raw_string_span`] to defer UTF-8 / escape decoding until needed
/// via [`TokenOndemand::decode_string_span`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StringSpan {
    /// Byte offset of the opening `"` byte in the input document.
    pub open: usize,
    /// Byte offset of the closing `"` byte in the input document.
    pub close: usize,
}

#[inline(never)]
unsafe fn skip_to_close_deep_ptr(
    mut tp: *const u32,
    te: *const u32,
    dp: *const u8,
    mut d: i32,
) -> (*const u32, i32) {
    unsafe {
        // 4-way software-pipelined MLP batch when depth >= 4 cannot reach 0 mid-batch.
        while d >= 4 && tp.add(4) <= te {
            let p0 = *tp as usize;
            let p1 = *tp.add(1) as usize;
            let p2 = *tp.add(2) as usize;
            let p3 = *tp.add(3) as usize;
            let c0 = *dp.add(p0) | 0x20;
            let c1 = *dp.add(p1) | 0x20;
            let c2 = *dp.add(p2) | 0x20;
            let c3 = *dp.add(p3) | 0x20;
            d += i32::from(c0 == b'{') - i32::from(c0 == b'}') + i32::from(c1 == b'{')
                - i32::from(c1 == b'}')
                + i32::from(c2 == b'{')
                - i32::from(c2 == b'}')
                + i32::from(c3 == b'{')
                - i32::from(c3 == b'}');
            tp = tp.add(4);
            if d == 0 {
                break;
            }
        }
    }
    (tp, d)
}

#[inline(always)]
unsafe fn skip_to_close_ptr(mut tp: *const u32, te: *const u32, dp: *const u8) -> *const u32 {
    let mut depth = 1i32;
    while tp < te {
        unsafe {
            let pos = *tp as usize;
            tp = tp.add(1);
            let c = *dp.add(pos) | 0x20;
            if c == b'}' {
                depth -= 1;
                if depth == 0 {
                    break;
                }
            } else if c == b'{' {
                depth += 1;
                if depth == 4 {
                    (tp, depth) = skip_to_close_deep_ptr(tp, te, dp, depth);
                    if depth == 0 {
                        break;
                    }
                }
            }
        }
    }
    tp
}

#[inline(always)]
unsafe fn ptr_has_backslash(mut p: *const u8, end: *const u8) -> bool {
    unsafe {
        while p.add(8) <= end {
            let eq = u64::from_le((p as *const u64).read_unaligned()) ^ 0x5C5C_5C5C_5C5C_5C5C;
            if (eq.wrapping_sub(0x0101_0101_0101_0101) & !eq & 0x8080_8080_8080_8080) != 0 {
                return true;
            }
            p = p.add(8);
        }
        while p < end {
            if *p == b'\\' {
                return true;
            }
            p = p.add(1);
        }
        false
    }
}

/// Forward-only pull-style On-Demand cursor over [`CompactIndex`] `u32` token offsets.
pub struct TokenOndemand<'a, 's> {
    doc: &'a [u8],
    doc_ptr: *const u8,
    doc_len: usize,
    safe_end: usize,
    tok_ptr: *const u32,
    tok_end: *const u32,
    bs_block_bits: &'s [u64],
    has_ctrl_error: bool,
    has_backslash: bool,
    in_bmi: bool,
}

impl<'a, 's> TokenOndemand<'a, 's> {
    #[inline(always)]
    fn from_index(doc: &'a [u8], index: &'s CompactIndex, in_bmi: bool) -> Self {
        let tok_ptr = index.tokens.as_ptr();
        let tok_end = unsafe { tok_ptr.add(index.tokens.len()) };
        Self {
            doc,
            doc_ptr: doc.as_ptr(),
            doc_len: doc.len(),
            safe_end: doc.len().saturating_sub(24),
            tok_ptr,
            tok_end,
            bs_block_bits: index.bs_block_bits.as_slice(),
            has_ctrl_error: index.has_ctrl_error,
            has_backslash: index.has_backslash,
            in_bmi,
        }
    }

    #[allow(dead_code)]
    #[inline(always)]
    pub(crate) fn tok_ptr(&self) -> *const u32 {
        self.tok_ptr
    }

    #[allow(dead_code)]
    #[inline(always)]
    pub(crate) unsafe fn set_tok_ptr(&mut self, tp: *const u32) {
        self.tok_ptr = tp;
    }

    #[allow(dead_code)]
    #[inline(always)]
    pub(crate) unsafe fn fork_at(&self, tp: *const u32) -> Self {
        Self {
            doc: self.doc,
            doc_ptr: self.doc_ptr,
            doc_len: self.doc_len,
            safe_end: self.safe_end,
            tok_ptr: tp,
            tok_end: self.tok_end,
            bs_block_bits: self.bs_block_bits,
            has_ctrl_error: self.has_ctrl_error,
            has_backslash: self.has_backslash,
            in_bmi: self.in_bmi,
        }
    }

    /// Scan raw UTF-8 `bytes` with fused Stage-1 SIMD UTF-8 validation reusing `scratch`.
    pub fn from_bytes(
        bytes: &'a [u8],
        scratch: &'s mut ParserScratch,
    ) -> Result<Self, JsonParseError> {
        crate::index_parser::check_doc_bytes(bytes)?;
        json_scan::scan_tokens_only_bytes_into(bytes, &mut scratch.index);
        if scratch.index.end_in_string {
            return Err(crate::index_parser::unterminated_string_error(
                bytes,
                &scratch.index,
            ));
        }
        scratch.index.ensure_utf8_valid(bytes)?;
        Ok(Self::from_index(bytes, &scratch.index, false))
    }

    /// Scan raw UTF-8 `bytes` with fused Stage-1 SIMD UTF-8 validation reusing `scratch`
    /// and run `f` inside a single BMI2/LZCNT region.
    #[inline(always)]
    pub fn with_bytes_scratch<R, F>(
        bytes: &'a [u8],
        scratch: &mut ParserScratch,
        f: F,
    ) -> Result<R, JsonParseError>
    where
        F: FnOnce(&mut TokenOndemand<'a, '_>) -> Result<R, JsonParseError>,
    {
        crate::index_parser::check_doc_bytes(bytes)?;
        json_scan::scan_tokens_only_bytes_into(bytes, &mut scratch.index);
        if scratch.index.end_in_string {
            return Err(crate::index_parser::unterminated_string_error(
                bytes,
                &scratch.index,
            ));
        }
        scratch.index.ensure_utf8_valid(bytes)?;
        #[cfg(target_arch = "x86_64")]
        if crate::detect::bmi2_popcnt() {
            #[target_feature(enable = "bmi1,bmi2,lzcnt,popcnt")]
            unsafe fn run_bmi<'a, R, F>(
                doc: &'a [u8],
                index: &CompactIndex,
                f: F,
            ) -> Result<R, JsonParseError>
            where
                F: FnOnce(&mut TokenOndemand<'a, '_>) -> Result<R, JsonParseError>,
            {
                let mut od = TokenOndemand::from_index(doc, index, true);
                f(&mut od)
            }
            return unsafe { run_bmi(bytes, &scratch.index, f) };
        }
        let mut od = TokenOndemand::from_index(bytes, &scratch.index, false);
        f(&mut od)
    }

    /// Scan `input` with token-only Stage 1 reusing `scratch` and return a pull cursor.
    pub fn from_scratch(
        input: &'a str,
        scratch: &'s mut ParserScratch,
    ) -> Result<Self, JsonParseError> {
        let doc = check_doc_len(input)?;
        json_scan::scan_tokens_only_into(doc, &mut scratch.index);
        if scratch.index.end_in_string {
            return Err(crate::index_parser::unterminated_string_error(
                doc,
                &scratch.index,
            ));
        }
        Ok(Self::from_index(doc, &scratch.index, false))
    }

    /// Scan `input` reusing `scratch` and run `f` inside a single BMI2/LZCNT region.
    #[inline(always)]
    pub fn with_scratch<R, F>(
        input: &'a str,
        scratch: &mut ParserScratch,
        f: F,
    ) -> Result<R, JsonParseError>
    where
        F: FnOnce(&mut TokenOndemand<'a, '_>) -> Result<R, JsonParseError>,
    {
        let doc = check_doc_len(input)?;
        json_scan::scan_tokens_only_into(doc, &mut scratch.index);
        if scratch.index.end_in_string {
            return Err(crate::index_parser::unterminated_string_error(
                doc,
                &scratch.index,
            ));
        }
        #[cfg(target_arch = "x86_64")]
        if crate::detect::bmi2_popcnt() {
            #[target_feature(enable = "bmi1,bmi2,lzcnt,popcnt")]
            unsafe fn run_bmi<'a, R, F>(
                doc: &'a [u8],
                index: &CompactIndex,
                f: F,
            ) -> Result<R, JsonParseError>
            where
                F: FnOnce(&mut TokenOndemand<'a, '_>) -> Result<R, JsonParseError>,
            {
                let mut od = TokenOndemand::from_index(doc, index, true);
                f(&mut od)
            }
            return unsafe { run_bmi(doc, &scratch.index, f) };
        }
        let mut od = TokenOndemand::from_index(doc, &scratch.index, false);
        f(&mut od)
    }

    /// Return a [`TokenValue`] positioned at the root JSON value.
    #[inline(always)]
    pub fn root(&mut self) -> Result<TokenValue<'_, 'a, 's>, JsonParseError> {
        if self.tok_ptr >= self.tok_end {
            return Err(error_at_static(
                self.doc,
                self.doc_len,
                "Unexpected end of input",
            ));
        }
        Ok(TokenValue { cur: Some(self) })
    }

    /// Navigate from the root JSON value by RFC 6901 JSON Pointer.
    #[inline(always)]
    pub fn at_pointer(&mut self, pointer: &str) -> Result<TokenValue<'_, 'a, 's>, JsonParseError> {
        self.root()?.at_pointer(pointer)
    }

    /// Verify no trailing JSON tokens remain after the root value.
    #[inline(always)]
    pub fn finish(&self) -> Result<(), JsonParseError> {
        if self.tok_ptr < self.tok_end {
            let pos = unsafe { *self.tok_ptr as usize };
            return Err(error_at_static(
                self.doc,
                pos,
                "Unexpected content after JSON value",
            ));
        }
        Ok(())
    }

    /// Decode a previously captured [`StringSpan`], borrowing zero-copy when clean or
    /// unescaping into `buf` when escapes are present.
    #[inline(always)]
    pub fn decode_string_span<'b>(
        &self,
        span: StringSpan,
        buf: &'b mut Vec<u8>,
    ) -> Result<&'b str, JsonParseError>
    where
        'a: 'b,
    {
        if span.open >= span.close
            || span.close >= self.doc.len()
            || self.doc[span.open] != b'"'
            || self.doc[span.close] != b'"'
        {
            return Err(error_at_static(
                self.doc,
                span.open.min(self.doc.len()),
                "Invalid string span",
            ));
        }
        let (cs, close) = (span.open + 1, span.close);
        let raw = &self.doc[cs..close];
        if self.has_ctrl_error
            && let Some(rel) = find_ctrl_swar(raw)
        {
            return Err(error_at_static(
                self.doc,
                cs + rel,
                "Unescaped control character in string",
            ));
        }
        if self.has_backslash
            && span_may_have_backslash(self.bs_block_bits, cs, close)
            && let Some(rel) = find_backslash_swar(raw)
        {
            buf.clear();
            unsafe { unescape_span(self.doc, cs, close, cs + rel, buf)? };
            return core::str::from_utf8(buf.as_slice())
                .map_err(|_| error_at_static(self.doc, cs, "Invalid UTF-8 in string"));
        }
        core::str::from_utf8(raw)
            .map_err(|_| error_at_static(self.doc, cs, "Invalid UTF-8 in string"))
    }

    #[inline(always)]
    fn parse_f64_at(&self, pos: usize, end_bound: usize) -> Result<f64, &'static str> {
        if self.in_bmi {
            if end_bound <= self.safe_end {
                unsafe { parse_number_f64_fast(self.doc, pos) }
            } else {
                unsafe { parse_number_f64_cold(self.doc, pos) }
            }
        } else {
            parse_number_f64_bounded(self.doc, pos, end_bound, false)
        }
    }

    #[inline(always)]
    fn skip_to_close(&mut self) {
        self.tok_ptr = unsafe { skip_to_close_ptr(self.tok_ptr, self.tok_end, self.doc_ptr) };
    }

    #[inline(always)]
    fn skip_value(&mut self) {
        if self.tok_ptr >= self.tok_end {
            return;
        }
        let pos = unsafe { *self.tok_ptr as usize };
        self.tok_ptr = unsafe { self.tok_ptr.add(1) };
        let b = unsafe { *self.doc_ptr.add(pos) };
        if (b | 0x20) == b'{' {
            self.skip_to_close();
        }
    }

    #[inline(always)]
    fn at(&self) -> Result<(usize, u8), JsonParseError> {
        if self.tok_ptr >= self.tok_end {
            return Err(cold_err_static(
                self.doc,
                self.doc_len,
                "Unexpected end of input",
            ));
        }
        let pos = unsafe { *self.tok_ptr as usize };
        Ok((pos, unsafe { *self.doc_ptr.add(pos) }))
    }
}

/// View of one unread JSON value at a [`TokenOndemand`] cursor.
///
/// Dropping a `TokenValue` without consuming it automatically skips the value (including
/// nested objects/arrays) so the parent cursor stays aligned at the next sibling separator.
pub struct TokenValue<'c, 'a, 's> {
    cur: Option<&'c mut TokenOndemand<'a, 's>>,
}

impl Drop for TokenValue<'_, '_, '_> {
    #[inline(always)]
    fn drop(&mut self) {
        if let Some(cur) = self.cur.take() {
            cur.skip_value();
        }
    }
}

#[cold]
#[inline(never)]
fn token_value_consumed() -> ! {
    panic!("TokenValue consumed");
}

impl<'c, 'a, 's> TokenValue<'c, 'a, 's> {
    #[inline(always)]
    fn cur_ref(&self) -> &TokenOndemand<'a, 's> {
        self.cur
            .as_deref()
            .unwrap_or_else(|| token_value_consumed())
    }

    #[allow(dead_code)]
    #[inline(always)]
    pub(crate) fn from_cur(cur: &'c mut TokenOndemand<'a, 's>) -> Self {
        Self { cur: Some(cur) }
    }

    #[allow(dead_code)]
    #[inline(always)]
    pub(crate) fn into_cur(mut self) -> &'c mut TokenOndemand<'a, 's> {
        self.take_cur()
    }

    #[inline(always)]
    fn take_cur(&mut self) -> &'c mut TokenOndemand<'a, 's> {
        self.cur.take().unwrap_or_else(|| token_value_consumed())
    }

    #[allow(dead_code)]
    #[inline(always)]
    pub(crate) fn tok_ptr(&self) -> *const u32 {
        self.cur_ref().tok_ptr
    }

    #[inline(always)]
    pub(crate) fn doc_and_tok(&self) -> (&'a [u8], *const u32, *const u32) {
        let c = self.cur_ref();
        (c.doc, c.tok_ptr, c.tok_end)
    }

    #[inline(always)]
    pub(crate) unsafe fn fork_cur_at(&self, tp: *const u32) -> TokenOndemand<'a, 's> {
        unsafe { self.cur_ref().fork_at(tp) }
    }

    /// Borrow a zero-copy `&'a str` directly from the input slice without touching any scratch buffer.
    ///
    /// Returns `Ok(Ok(s))` on clean unescaped strings, `Ok(Err(true))` if the string contains escapes,
    /// and `Ok(Err(false))` if the token is not a string.
    #[inline(always)]
    pub(crate) fn into_borrowed_str_only(
        mut self,
    ) -> Result<Result<&'a str, bool>, JsonParseError> {
        let cur = self.take_cur();
        let Some((cs, close)) = Self::str_span_of(cur)? else {
            return Ok(Err(false));
        };
        if cur.has_backslash
            && span_may_have_backslash(cur.bs_block_bits, cs, close)
            && find_backslash_swar(unsafe { cur.doc.get_unchecked(cs..close) }).is_some()
        {
            return Ok(Err(true));
        }
        Ok(Ok(unsafe {
            str::from_utf8_unchecked(cur.doc.get_unchecked(cs..close))
        }))
    }

    /// Inspect the first byte of the current value without consuming it.
    #[inline(always)]
    pub fn peek_byte(&self) -> Result<u8, JsonParseError> {
        Ok(self.cur_ref().at()?.1)
    }

    /// Return `true` if the current value starts with JSON `null` (without consuming it).
    #[inline(always)]
    pub fn is_null(&self) -> Result<bool, JsonParseError> {
        Ok(self.cur_ref().at()?.1 == b'n')
    }

    /// Explicitly skip the current value (and any nested subtree).
    #[inline(always)]
    pub fn skip(mut self) {
        if let Some(cur) = self.cur.take() {
            cur.skip_value();
        }
    }

    /// Navigate from this JSON value using an RFC 6901 JSON Pointer.
    #[inline(always)]
    pub fn at_pointer(mut self, pointer: &str) -> Result<TokenValue<'c, 'a, 's>, JsonParseError> {
        let cur = self.take_cur();
        step_pointer(cur, pointer)?;
        Ok(TokenValue { cur: Some(cur) })
    }

    /// Expect a JSON object `{ ... }` and return a forward-only [`ObjectCursor`].
    #[inline(always)]
    pub fn object(mut self) -> Result<ObjectCursor<'c, 'a, 's>, JsonParseError> {
        let cur = self.take_cur();
        let (pos, b) = cur.at()?;
        if b != b'{' {
            return Err(cold_err_static(cur.doc, pos, "Expected object"));
        }
        cur.tok_ptr = unsafe { cur.tok_ptr.add(1) };
        if cur.tok_ptr < cur.tok_end {
            let np = unsafe { *cur.tok_ptr as usize };
            if unsafe { *cur.doc_ptr.add(np) } == b'}' {
                cur.tok_ptr = unsafe { cur.tok_ptr.add(1) };
                return Ok(ObjectCursor {
                    cur,
                    closed: true,
                    expect_sep: false,
                });
            }
        }
        Ok(ObjectCursor {
            cur,
            closed: false,
            expect_sep: false,
        })
    }

    /// Expect a JSON array `[ ... ]` and return a forward-only [`ArrayCursor`].
    #[inline(always)]
    pub fn array(mut self) -> Result<ArrayCursor<'c, 'a, 's>, JsonParseError> {
        let cur = self.take_cur();
        let (pos, b) = cur.at()?;
        if b != b'[' {
            return Err(cold_err_static(cur.doc, pos, "Expected array"));
        }
        cur.tok_ptr = unsafe { cur.tok_ptr.add(1) };
        if cur.tok_ptr < cur.tok_end {
            let np = unsafe { *cur.tok_ptr as usize };
            if unsafe { *cur.doc_ptr.add(np) } == b']' {
                cur.tok_ptr = unsafe { cur.tok_ptr.add(1) };
                return Ok(ArrayCursor {
                    cur,
                    closed: true,
                    expect_sep: false,
                });
            }
        }
        Ok(ArrayCursor {
            cur,
            closed: false,
            expect_sep: false,
        })
    }

    /// Record the [`StringSpan`] of a JSON string without decoding or unescaping it yet.
    ///
    /// Returns `Ok(None)` and skips the value if the current token is not a string.
    #[inline(always)]
    pub fn raw_string_span(mut self) -> Result<Option<StringSpan>, JsonParseError> {
        let cur = self.take_cur();
        let (pos, b) = cur.at()?;
        if b != b'"' {
            cur.skip_value();
            return Ok(None);
        }
        cur.tok_ptr = unsafe { cur.tok_ptr.add(1) };
        let next_tok = unsafe { *cur.tok_ptr as usize };
        let close = closing_quote_from_next(cur.doc, pos, next_tok)?;
        Ok(Some(StringSpan { open: pos, close }))
    }

    #[inline(always)]
    fn str_span_of(
        cur: &mut TokenOndemand<'a, 's>,
    ) -> Result<Option<(usize, usize)>, JsonParseError> {
        let (pos, b) = cur.at()?;
        if b != b'"' {
            cur.skip_value();
            return Ok(None);
        }
        cur.tok_ptr = unsafe { cur.tok_ptr.add(1) };
        let next_tok = unsafe { *cur.tok_ptr as usize };
        let close = closing_quote_from_next(cur.doc, pos, next_tok)?;
        let cs = pos + 1;
        if cur.has_ctrl_error
            && let Some(rel) = find_ctrl_swar(unsafe { cur.doc.get_unchecked(cs..close) })
        {
            return Err(error_at_static(
                cur.doc,
                cs + rel,
                "Unescaped control character in string",
            ));
        }
        Ok(Some((cs, close)))
    }

    #[inline(always)]
    fn skip_non_num(cur: &mut TokenOndemand<'a, 's>, tp_next: *const u32, b: u8) {
        cur.tok_ptr = tp_next;
        if (b | 0x20) == b'{' {
            cur.skip_to_close();
        }
    }

    /// Decode a JSON string, borrowing directly when unescaped or unescaping into reusable `buf`.
    ///
    /// Returns `Ok(None)` and skips the value if the current token is not a string.
    #[inline(always)]
    pub fn as_str_in<'b>(mut self, buf: &'b mut Vec<u8>) -> Result<Option<&'b str>, JsonParseError>
    where
        'a: 'b,
    {
        let cur = self.take_cur();
        let Some((cs, close)) = Self::str_span_of(cur)? else {
            return Ok(None);
        };
        if cur.has_backslash
            && span_may_have_backslash(cur.bs_block_bits, cs, close)
            && let Some(rel) = find_backslash_swar(unsafe { cur.doc.get_unchecked(cs..close) })
        {
            buf.clear();
            unsafe {
                unescape_span(cur.doc, cs, close, cs + rel, buf)?;
                return Ok(Some(str::from_utf8_unchecked(buf.as_slice())));
            }
        }
        Ok(Some(unsafe {
            str::from_utf8_unchecked(cur.doc.get_unchecked(cs..close))
        }))
    }

    /// Decode a JSON string, returning [`DecodedStr::Borrowed`] (`&'a str`) zero-copy when
    /// unescaped or [`DecodedStr::Unescaped`] (`&'b str`) backed by `buf` when escapes exist.
    #[allow(dead_code)]
    #[inline(always)]
    pub(crate) fn decode_str_ref<'b>(
        mut self,
        buf: &'b mut Vec<u8>,
    ) -> Result<Option<DecodedStr<'a, 'b>>, JsonParseError> {
        let cur = self.take_cur();
        let Some((cs, close)) = Self::str_span_of(cur)? else {
            return Ok(None);
        };
        if cur.has_backslash
            && span_may_have_backslash(cur.bs_block_bits, cs, close)
            && let Some(rel) = find_backslash_swar(unsafe { cur.doc.get_unchecked(cs..close) })
        {
            buf.clear();
            unsafe {
                unescape_span(cur.doc, cs, close, cs + rel, buf)?;
                return Ok(Some(DecodedStr::Unescaped(str::from_utf8_unchecked(
                    buf.as_slice(),
                ))));
            }
        }
        Ok(Some(DecodedStr::Borrowed(unsafe {
            str::from_utf8_unchecked(cur.doc.get_unchecked(cs..close))
        })))
    }

    /// Decode a JSON string into a `Cow<str>`, borrowing zero-copy when unescaped.
    #[inline(always)]
    pub fn as_str(mut self) -> Result<Option<Cow<'a, str>>, JsonParseError> {
        let cur = self.take_cur();
        let Some((cs, close)) = Self::str_span_of(cur)? else {
            return Ok(None);
        };
        if cur.has_backslash
            && span_may_have_backslash(cur.bs_block_bits, cs, close)
            && let Some(rel) = find_backslash_swar(unsafe { cur.doc.get_unchecked(cs..close) })
        {
            let mut buf = Vec::with_capacity(close - cs);
            unsafe {
                unescape_span(cur.doc, cs, close, cs + rel, &mut buf)?;
                return Ok(Some(Cow::Owned(String::from_utf8_unchecked(buf))));
            }
        }
        Ok(Some(Cow::Borrowed(unsafe {
            str::from_utf8_unchecked(cur.doc.get_unchecked(cs..close))
        })))
    }

    /// Parse a JSON number as `u64`, or return `Ok(None)` if not a number (or out of `u64` range).
    #[inline(always)]
    pub fn as_u64(mut self) -> Result<Option<u64>, JsonParseError> {
        let cur = self.take_cur();
        let (pos, b) = cur.at()?;
        let tp_next = unsafe { cur.tok_ptr.add(1) };
        if b.is_ascii_digit() {
            cur.tok_ptr = tp_next;
            let end_bound = unsafe { *tp_next as usize };
            if let Some(v) = fast_uint_digits(cur.doc, pos, end_bound, 19) {
                return Ok(Some(v));
            }
            return parse_u64_cold(cur.doc, pos, end_bound);
        }
        if b == b'-' {
            cur.tok_ptr = tp_next;
            return parse_u64_cold(cur.doc, pos, unsafe { *tp_next as usize });
        }
        Self::skip_non_num(cur, tp_next, b);
        Ok(None)
    }

    /// Parse a JSON number as `i64`, or return `Ok(None)` if not a number (or out of `i64` range).
    #[inline(always)]
    pub fn as_i64(mut self) -> Result<Option<i64>, JsonParseError> {
        let cur = self.take_cur();
        let (pos, b) = cur.at()?;
        let tp_next = unsafe { cur.tok_ptr.add(1) };
        if b.is_ascii_digit() {
            cur.tok_ptr = tp_next;
            let end_bound = unsafe { *tp_next as usize };
            if let Some(v) = fast_uint_digits(cur.doc, pos, end_bound, 18) {
                return Ok(Some(v as i64));
            }
            return parse_i64_cold(cur.doc, pos, end_bound);
        }
        if b == b'-' {
            cur.tok_ptr = tp_next;
            let end_bound = unsafe { *tp_next as usize };
            if let Some(v) = fast_uint_digits(cur.doc, pos + 1, end_bound, 18) {
                return Ok(Some(-(v as i64)));
            }
            return parse_i64_cold(cur.doc, pos, end_bound);
        }
        Self::skip_non_num(cur, tp_next, b);
        Ok(None)
    }

    /// Parse a JSON number directly as `f64`, or return `Ok(None)` if not a number.
    #[inline(always)]
    pub fn as_f64(mut self) -> Result<Option<f64>, JsonParseError> {
        let cur = self.take_cur();
        let (pos, b) = cur.at()?;
        let tp_next = unsafe { cur.tok_ptr.add(1) };
        if b == b'-' || b.is_ascii_digit() {
            cur.tok_ptr = tp_next;
            let end_bound = unsafe { *tp_next as usize };
            return cur
                .parse_f64_at(pos, end_bound)
                .map(Some)
                .map_err(|e| error_at_static(cur.doc, pos, e));
        }
        Self::skip_non_num(cur, tp_next, b);
        Ok(None)
    }

    /// Parse a JSON boolean literal, or return `Ok(None)` for non-boolean values.
    #[inline(always)]
    pub fn as_bool(mut self) -> Result<Option<bool>, JsonParseError> {
        let cur = self.take_cur();
        let (pos, b) = cur.at()?;
        let lit = match b {
            b't' | b'T' => (&b"true"[..], true),
            b'f' | b'F' => (&b"false"[..], false),
            _ => {
                cur.skip_value();
                return Ok(None);
            }
        };
        cur.tok_ptr = unsafe { cur.tok_ptr.add(1) };
        let end_bound = unsafe { *cur.tok_ptr as usize };
        check_literal_ws(cur.doc, pos, end_bound, lit.0)?;
        Ok(Some(lit.1))
    }

    /// Validate a `null` literal and consume it.
    #[cfg(feature = "venturi")]
    #[inline(always)]
    pub(crate) fn skip_null(mut self) -> Result<(), JsonParseError> {
        let cur = self.take_cur();
        let (pos, b) = cur.at()?;
        if b != b'n' {
            cur.skip_value();
            return Ok(());
        }
        cur.tok_ptr = unsafe { cur.tok_ptr.add(1) };
        let end_bound = unsafe { *cur.tok_ptr as usize };
        check_literal_ws(cur.doc, pos, end_bound, b"null")
    }

    /// Expect a JSON `null` literal and consume it, returning an error if not `null`.
    #[allow(dead_code)]
    #[inline(always)]
    pub(crate) fn expect_null(mut self) -> Result<(), JsonParseError> {
        let cur = self.take_cur();
        let (pos, b) = cur.at()?;
        if b != b'n' {
            return Err(error_at_static(cur.doc, pos, "Expected null"));
        }
        cur.tok_ptr = unsafe { cur.tok_ptr.add(1) };
        let end_bound = unsafe { *cur.tok_ptr as usize };
        check_literal_ws(cur.doc, pos, end_bound, b"null")
    }

    /// Parse a JSON number directly as [`crate::value::Number`], or return `Ok(None)` if not numeric.
    #[allow(dead_code)]
    #[inline(always)]
    pub(crate) fn into_number(mut self) -> Result<Option<crate::value::Number>, JsonParseError> {
        let cur = self.take_cur();
        let (pos, b) = cur.at()?;
        let tp_next = unsafe { cur.tok_ptr.add(1) };
        if b.is_ascii_digit() {
            cur.tok_ptr = tp_next;
            let end_bound = unsafe { *tp_next as usize };
            if let Some(v) = fast_uint_digits(cur.doc, pos, end_bound, 18) {
                return Ok(Some(crate::value::Number::I64(v as i64)));
            }
            return parse_number_ptr_bounded_in(cur.doc, pos, end_bound, cur.in_bmi)
                .map(Some)
                .map_err(|e| error_at_static(cur.doc, pos, e));
        }
        if b == b'-' {
            cur.tok_ptr = tp_next;
            let end_bound = unsafe { *tp_next as usize };
            return parse_number_ptr_bounded_in(cur.doc, pos, end_bound, cur.in_bmi)
                .map(Some)
                .map_err(|e| error_at_static(cur.doc, pos, e));
        }
        Self::skip_non_num(cur, tp_next, b);
        Ok(None)
    }

    /// Consume the current JSON value and return its exact trimmed `&'a str` source slice.
    #[inline]
    pub fn raw_slice(mut self) -> Result<&'a str, JsonParseError> {
        let cur = self.take_cur();
        let (pos, b) = cur.at()?;
        let end_pos = match b {
            b'{' | b'[' => {
                let expected_close = if b == b'{' { b'}' } else { b']' };
                cur.tok_ptr = unsafe { cur.tok_ptr.add(1) };
                cur.skip_to_close();
                let last_tok = unsafe { *cur.tok_ptr.sub(1) as usize };
                if last_tok <= pos || last_tok >= cur.doc_len || cur.doc[last_tok] != expected_close
                {
                    return Err(error_at_static(cur.doc, pos, "Unterminated container"));
                }
                last_tok + 1
            }
            b'"' => {
                cur.tok_ptr = unsafe { cur.tok_ptr.add(1) };
                let next_tok = unsafe { *cur.tok_ptr as usize };
                let close = closing_quote_from_next(cur.doc, pos, next_tok)?;
                if cur.has_ctrl_error
                    && let Some(rel) = find_ctrl_swar(&cur.doc[pos + 1..close])
                {
                    return Err(error_at_static(
                        cur.doc,
                        pos + 1 + rel,
                        "Unescaped control character in string",
                    ));
                }
                close + 1
            }
            b't' => {
                cur.tok_ptr = unsafe { cur.tok_ptr.add(1) };
                let bound = unsafe { (*cur.tok_ptr as usize).min(cur.doc_len) };
                check_literal_ws(cur.doc, pos, bound, b"true")?;
                pos + 4
            }
            b'f' => {
                cur.tok_ptr = unsafe { cur.tok_ptr.add(1) };
                let bound = unsafe { (*cur.tok_ptr as usize).min(cur.doc_len) };
                check_literal_ws(cur.doc, pos, bound, b"false")?;
                pos + 5
            }
            b'n' => {
                cur.tok_ptr = unsafe { cur.tok_ptr.add(1) };
                let bound = unsafe { (*cur.tok_ptr as usize).min(cur.doc_len) };
                check_literal_ws(cur.doc, pos, bound, b"null")?;
                pos + 4
            }
            b'-' | b'0'..=b'9' => {
                cur.tok_ptr = unsafe { cur.tok_ptr.add(1) };
                let bound = unsafe { (*cur.tok_ptr as usize).min(cur.doc_len) };
                cur.parse_f64_at(pos, bound)
                    .map_err(|e| error_at_static(cur.doc, pos, e))?;
                let mut end = bound;
                while end > pos && matches!(cur.doc[end - 1], b' ' | b'\t' | b'\r' | b'\n') {
                    end -= 1;
                }
                end
            }
            _ => return Err(error_at_static(cur.doc, pos, "Expected value")),
        };
        Ok(unsafe { str::from_utf8_unchecked(&cur.doc[pos..end_pos]) })
    }

    #[allow(dead_code)]
    #[inline(always)]
    pub(crate) fn raw_value_slice(self) -> Result<&'a str, JsonParseError> {
        self.raw_slice()
    }

    /// Validate and serialize the current JSON value to compact JSON using a sub-cursor.
    #[cfg(feature = "venturi")]
    #[cold]
    #[inline(never)]
    pub(crate) fn into_compact_string(mut self) -> Result<std::string::String, JsonParseError> {
        let cur = self.take_cur();
        let (pos, b) = cur.at()?;
        let end_pos = if b == b'{' || b == b'[' {
            let expected_close = if b == b'{' { b'}' } else { b']' };
            cur.tok_ptr = unsafe { cur.tok_ptr.add(1) };
            cur.skip_to_close();
            let last_tok = unsafe { *cur.tok_ptr.sub(1) as usize };
            if last_tok <= pos || last_tok >= cur.doc_len || cur.doc[last_tok] != expected_close {
                return Err(error_at_static(cur.doc, pos, "Unterminated container"));
            }
            last_tok + 1
        } else if b == b'"' {
            cur.tok_ptr = unsafe { cur.tok_ptr.add(1) };
            let next_tok = unsafe { *cur.tok_ptr as usize };
            closing_quote_from_next(cur.doc, pos, next_tok)? + 1
        } else {
            cur.tok_ptr = unsafe { cur.tok_ptr.add(1) };
            unsafe { (*cur.tok_ptr as usize).min(cur.doc_len) }
        };
        let sub = unsafe { str::from_utf8_unchecked(&cur.doc[pos..end_pos]) };
        let mut out = String::new();
        crate::pool::with_tls_scratch(|sc| {
            let mut od = crate::ondemand::LazyOndemand::from_scratch(sub, sc)?;
            out = od.root()?.to_compact_string()?;
            od.finish()
        })?;
        Ok(out)
    }
}

#[cold]
#[inline(never)]
fn match_escaped_token_key(
    cur: &mut TokenOndemand<'_, '_>,
    kp: usize,
    colon_pos: usize,
    target: &[u8],
) -> Result<bool, JsonParseError> {
    let close = closing_quote_from_next(cur.doc, kp, colon_pos)?;
    let cs = kp + 1;
    let raw = unsafe { cur.doc.get_unchecked(cs..close) };
    let decoded = decode_string(raw, cs, cur.doc)?;
    Ok(decoded.as_bytes() == target)
}

#[cold]
#[inline(never)]
fn match_key_slow_token(
    cur: &mut TokenOndemand<'_, '_>,
    kp: usize,
    colon_pos: usize,
    target: &[u8],
    target_clean: bool,
) -> Result<bool, JsonParseError> {
    let close = closing_quote_from_next(cur.doc, kp, colon_pos)?;
    let cs = kp + 1;
    if cur.has_ctrl_error
        && let Some(rel) = find_ctrl_swar(unsafe { cur.doc.get_unchecked(cs..close) })
    {
        return Err(error_at_static(
            cur.doc,
            cs + rel,
            "Unescaped control character in string",
        ));
    }
    if cur.has_backslash
        && span_may_have_backslash(cur.bs_block_bits, cs, close)
        && find_backslash_swar(unsafe { cur.doc.get_unchecked(cs..close) }).is_some()
    {
        let decoded = decode_string(unsafe { cur.doc.get_unchecked(cs..close) }, cs, cur.doc)?;
        return Ok(decoded.as_bytes() == target);
    }
    Ok(!target_clean && unsafe { cur.doc.get_unchecked(cs..close) == target })
}

/// Forward-only cursor inside a JSON object (`{ ... }`).
///
/// Automatically advances to the matching `}` when dropped.
pub struct ObjectCursor<'c, 'a, 's> {
    cur: &'c mut TokenOndemand<'a, 's>,
    closed: bool,
    expect_sep: bool,
}

impl Drop for ObjectCursor<'_, '_, '_> {
    #[inline(always)]
    fn drop(&mut self) {
        if !self.closed {
            self.cur.skip_to_close();
        }
    }
}

impl<'c, 'a, 's> ObjectCursor<'c, 'a, 's> {
    #[inline(always)]
    pub(crate) fn doc_and_tok(&self) -> (&'a [u8], *const u32, *const u32) {
        (self.cur.doc, self.cur.tok_ptr, self.cur.tok_end)
    }
}

#[cfg(all(
    any(target_arch = "x86_64", target_arch = "x86"),
    target_feature = "sse2"
))]
#[target_feature(enable = "bmi1,bmi2,lzcnt,popcnt")]
#[inline(never)]
unsafe fn seek_field_core_bmi(
    cur: &mut TokenOndemand<'_, '_>,
    closed: &mut bool,
    expect_sep: &mut bool,
    target: &[u8],
    target_clean: bool,
) -> Result<bool, TokErr> {
    seek_field_core_impl(cur, closed, expect_sep, target, target_clean)
}

#[inline(never)]
fn seek_field_core(
    cur: &mut TokenOndemand<'_, '_>,
    closed: &mut bool,
    expect_sep: &mut bool,
    target: &[u8],
    target_clean: bool,
) -> Result<bool, TokErr> {
    seek_field_core_impl(cur, closed, expect_sep, target, target_clean)
}

#[inline(always)]
fn seek_field_core_impl(
    cur: &mut TokenOndemand<'_, '_>,
    closed: &mut bool,
    expect_sep: &mut bool,
    target: &[u8],
    target_clean: bool,
) -> Result<bool, TokErr> {
    let (dp, te, doc_len) = (cur.doc_ptr, cur.tok_end, cur.doc_len);
    let mut tp = cur.tok_ptr;
    if *expect_sep {
        if tp >= te {
            cur.tok_ptr = tp;
            *closed = true;
            return Err(TokErr::Static {
                pos: doc_len as u32,
                kind: StaticTokErr::UntermObj,
            });
        }
        let sp = unsafe { *tp as usize };
        let sep = unsafe { *dp.add(sp) };
        tp = unsafe { tp.add(1) };
        if sep == b',' {
            *expect_sep = false;
        } else if sep == b'}' {
            cur.tok_ptr = tp;
            *closed = true;
            return Ok(false);
        } else {
            cur.tok_ptr = tp;
            *closed = true;
            return Err(TokErr::Static {
                pos: sp as u32,
                kind: StaticTokErr::ExpectedCommaOrBrace,
            });
        }
    }
    let tlen = target.len();
    loop {
        let rem_bytes = (te as usize).wrapping_sub(tp as usize);
        if rem_bytes < 8 {
            cur.tok_ptr = tp;
            *closed = true;
            if rem_bytes >= 4 {
                let kp = unsafe { *tp as usize };
                if unsafe { *dp.add(kp) } != b'"' {
                    return Err(TokErr::Static {
                        pos: kp as u32,
                        kind: StaticTokErr::ExpectedQuote,
                    });
                }
                cur.tok_ptr = unsafe { tp.add(1) };
            }
            return Err(TokErr::Static {
                pos: doc_len as u32,
                kind: StaticTokErr::UntermObj,
            });
        }
        let kp = unsafe { *tp as usize };
        if unsafe { *dp.add(kp) } != b'"' {
            cur.tok_ptr = tp;
            *closed = true;
            return Err(TokErr::Static {
                pos: kp as u32,
                kind: StaticTokErr::ExpectedQuote,
            });
        }
        let colon_pos = unsafe { *tp.add(1) as usize };
        if unsafe { *dp.add(colon_pos) } != b':' {
            cur.tok_ptr = unsafe { tp.add(2) };
            *closed = true;
            return Err(TokErr::Static {
                pos: colon_pos as u32,
                kind: StaticTokErr::ExpectedCommaOrBrace,
            });
        }
        tp = unsafe { tp.add(2) };
        let matched = if target_clean
            && colon_pos.saturating_sub(kp + 2) >= tlen
            && unsafe { match_quoted_key_fast(dp.add(kp), target) }
        {
            if cur.has_ctrl_error
                && let Some(rel) =
                    find_ctrl_swar(unsafe { core::slice::from_raw_parts(dp.add(kp + 1), tlen) })
            {
                cur.tok_ptr = tp;
                *closed = true;
                return Err(TokErr::Static {
                    pos: (kp + 1 + rel) as u32,
                    kind: StaticTokErr::CtrlInString,
                });
            }
            true
        } else if target_clean {
            if cur.has_backslash
                && colon_pos.saturating_sub(kp + 2) > tlen
                && {
                    let first_c = unsafe { *dp.add(kp + 1) };
                    first_c == b'\\' || (tlen > 0 && first_c == target[0])
                }
                && span_may_have_backslash(cur.bs_block_bits, kp + 1, kp + 2 + tlen)
                && unsafe { ptr_has_backslash(dp.add(kp + 1), dp.add(kp + 2 + tlen)) }
            {
                match match_escaped_token_key(cur, kp, colon_pos, target) {
                    Ok(m) => m,
                    Err(_) => {
                        cur.tok_ptr = tp;
                        *closed = true;
                        return Err(TokErr::EscapedKey {
                            kp: kp as u32,
                            colon_pos: colon_pos as u32,
                        });
                    }
                }
            } else {
                false
            }
        } else {
            match match_key_slow_token(cur, kp, colon_pos, target, target_clean) {
                Ok(m) => m,
                Err(_) => {
                    cur.tok_ptr = tp;
                    *closed = true;
                    return Err(TokErr::SlowKey {
                        kp: kp as u32,
                        colon_pos: colon_pos as u32,
                    });
                }
            }
        };
        if matched {
            cur.tok_ptr = tp;
            *expect_sep = true;
            return Ok(true);
        }
        let after_bytes = (te as usize).wrapping_sub(tp as usize);
        if after_bytes >= 8 {
            let vp = unsafe { *tp as usize };
            let vb = unsafe { *dp.add(vp) };
            if (vb | 0x20) != b'{' {
                if vb != b'"' && matches!(vb, b'}' | b']' | b',' | b':') {
                    cur.tok_ptr = unsafe { tp.add(1) };
                    *closed = true;
                    return Err(TokErr::Static {
                        pos: vp as u32,
                        kind: StaticTokErr::ExpectedValue,
                    });
                }
                let sp = unsafe { *tp.add(1) as usize };
                tp = unsafe { tp.add(2) };
                let sep = unsafe { *dp.add(sp) };
                if sep == b',' {
                    continue;
                }
                cur.tok_ptr = tp;
                *closed = true;
                if sep == b'}' {
                    return Ok(false);
                }
                return Err(TokErr::Static {
                    pos: sp as u32,
                    kind: StaticTokErr::ExpectedCommaOrBrace,
                });
            }
            tp = unsafe { skip_to_close_ptr(tp.add(1), te, dp) };
        } else if tp < te {
            let vp = unsafe { *tp as usize };
            tp = unsafe { tp.add(1) };
            let vb = unsafe { *dp.add(vp) };
            if (vb | 0x20) == b'{' {
                tp = unsafe { skip_to_close_ptr(tp, te, dp) };
            } else if vb != b'"' && matches!(vb, b'}' | b']' | b',' | b':') {
                cur.tok_ptr = tp;
                *closed = true;
                return Err(TokErr::Static {
                    pos: vp as u32,
                    kind: StaticTokErr::ExpectedValue,
                });
            }
        }
        if tp >= te {
            cur.tok_ptr = tp;
            *closed = true;
            return Err(TokErr::Static {
                pos: doc_len as u32,
                kind: StaticTokErr::UntermObj,
            });
        }
        let sp = unsafe { *tp as usize };
        let sep = unsafe { *dp.add(sp) };
        tp = unsafe { tp.add(1) };
        if sep == b'}' {
            cur.tok_ptr = tp;
            *closed = true;
            return Ok(false);
        }
        if sep != b',' {
            cur.tok_ptr = tp;
            *closed = true;
            return Err(TokErr::Static {
                pos: sp as u32,
                kind: StaticTokErr::ExpectedCommaOrBrace,
            });
        }
    }
}

impl<'c, 'a, 's> ObjectCursor<'c, 'a, 's> {
    /// Mark this cursor done without skipping remaining tokens on drop (useful on early exit).
    #[inline(always)]
    pub fn abandon(mut self) {
        self.closed = true;
    }

    /// Speculatively match the first object key+colon literal (e.g. `b"\"id\":"`) in 1 word compare.
    ///
    /// Leaves the cursor completely untouched and returns `None` on any mismatch.
    #[inline(always)]
    pub(crate) fn try_expect_first_key_colon(
        &mut self,
        quoted_colon: &[u8],
    ) -> Option<TokenValue<'_, 'a, 's>> {
        let n = quoted_colon.len();
        if self.closed || self.expect_sep || n < 3 {
            return None;
        }
        let (dp, tp, te) = (self.cur.doc_ptr, self.cur.tok_ptr, self.cur.tok_end);
        if (te as usize).wrapping_sub(tp as usize) < 12 {
            return None;
        }
        let kp = unsafe { *tp as usize };
        let cp = unsafe { *tp.add(1) as usize };
        if kp.wrapping_add(n - 1) != cp
            || unsafe { !match_key_bytes_fast(dp.add(kp), quoted_colon) }
        {
            return None;
        }
        self.cur.tok_ptr = unsafe { tp.add(2) };
        self.expect_sep = true;
        Some(TokenValue {
            cur: Some(self.cur),
        })
    }

    /// Speculatively match `,` followed by `quoted_colon` (e.g. `b"\"name\":"`) in 1 word compare.
    ///
    /// Leaves the cursor completely untouched and returns `None` on any mismatch.
    #[inline(always)]
    pub(crate) fn try_expect_next_key_colon(
        &mut self,
        quoted_colon: &[u8],
    ) -> Option<TokenValue<'_, 'a, 's>> {
        let n = quoted_colon.len();
        if self.closed || !self.expect_sep || n < 3 {
            return None;
        }
        let (dp, tp, te) = (self.cur.doc_ptr, self.cur.tok_ptr, self.cur.tok_end);
        if (te as usize).wrapping_sub(tp as usize) < 16 {
            return None;
        }
        let sp = unsafe { *tp as usize };
        if unsafe { *dp.add(sp) } != b',' {
            return None;
        }
        let kp = unsafe { *tp.add(1) as usize };
        let cp = unsafe { *tp.add(2) as usize };
        if kp.wrapping_add(n - 1) != cp
            || unsafe { !match_key_bytes_fast(dp.add(kp), quoted_colon) }
        {
            return None;
        }
        self.cur.tok_ptr = unsafe { tp.add(3) };
        Some(TokenValue {
            cur: Some(self.cur),
        })
    }

    /// Speculatively consume the closing `}` of this object if positioned right after a field (or empty `{}`).
    #[inline(always)]
    pub(crate) fn try_expect_close(&mut self) -> bool {
        if self.closed {
            return true;
        }
        if !self.expect_sep {
            return false;
        }
        let (dp, tp, te) = (self.cur.doc_ptr, self.cur.tok_ptr, self.cur.tok_end);
        if (te as usize).wrapping_sub(tp as usize) < 4 {
            return false;
        }
        let sp = unsafe { *tp as usize };
        if unsafe { *dp.add(sp) } == b'}' {
            self.cur.tok_ptr = unsafe { tp.add(1) };
            self.closed = true;
            self.expect_sep = false;
            true
        } else {
            false
        }
    }

    /// Scan forward from the current position for `key`, returning its unread [`TokenValue`].
    ///
    /// Returns `Ok(None)` once the closing `}` is reached without finding `key`.
    #[inline(always)]
    pub fn try_find_field(
        &mut self,
        key: &str,
    ) -> Result<Option<TokenValue<'_, 'a, 's>>, JsonParseError> {
        if self.closed {
            return Ok(None);
        }
        let target = key.as_bytes();
        let tlen = target.len();
        let target_clean = is_clean_target(target);
        if target_clean && !self.cur.has_ctrl_error {
            let cur = &mut *self.cur;
            let (dp, te) = (cur.doc_ptr, cur.tok_end);
            let mut tp = cur.tok_ptr;
            let mut sep_ok = true;
            if self.expect_sep {
                if tp < te {
                    let sep = unsafe { *dp.add(*tp as usize) };
                    if sep == b',' {
                        tp = unsafe { tp.add(1) };
                        cur.tok_ptr = tp;
                        self.expect_sep = false;
                    } else if sep == b'}' {
                        cur.tok_ptr = unsafe { tp.add(1) };
                        self.closed = true;
                        return Ok(None);
                    } else {
                        sep_ok = false;
                    }
                } else {
                    sep_ok = false;
                }
            }
            if sep_ok {
                let mut steps = 0usize;
                while steps < 4 && (te as usize).wrapping_sub(tp as usize) >= 16 {
                    let kp = unsafe { *tp as usize };
                    let colon_pos = unsafe { *tp.add(1) as usize };
                    if unsafe { *dp.add(kp) != b'"' || *dp.add(colon_pos) != b':' } {
                        break;
                    }
                    if colon_pos.saturating_sub(kp + 2) >= tlen
                        && unsafe { match_quoted_key_fast(dp.add(kp), target) }
                    {
                        cur.tok_ptr = unsafe { tp.add(2) };
                        self.expect_sep = true;
                        return Ok(Some(TokenValue {
                            cur: Some(self.cur),
                        }));
                    }
                    if cur.has_backslash && colon_pos.saturating_sub(kp + 2) > tlen && {
                        let fc = unsafe { *dp.add(kp + 1) };
                        fc == b'\\' || (tlen > 0 && fc == target[0])
                    } {
                        break;
                    }
                    let vp = unsafe { *tp.add(2) as usize };
                    let vb = unsafe { *dp.add(vp) };
                    if (vb | 0x20) == b'{'
                        || (vb != b'"' && matches!(vb, b'}' | b']' | b',' | b':'))
                    {
                        break;
                    }
                    let sp = unsafe { *tp.add(3) as usize };
                    let sep = unsafe { *dp.add(sp) };
                    let next_tp = unsafe { tp.add(4) };
                    if sep == b',' {
                        tp = next_tp;
                        cur.tok_ptr = tp;
                        steps += 1;
                    } else if sep == b'}' {
                        cur.tok_ptr = next_tp;
                        self.closed = true;
                        return Ok(None);
                    } else {
                        break;
                    }
                }
            }
        }
        #[cfg(all(
            any(target_arch = "x86_64", target_arch = "x86"),
            target_feature = "sse2"
        ))]
        let seek_res = if self.cur.in_bmi {
            // SAFETY: `self.cur.in_bmi` is only set after runtime `detect::bmi2_popcnt()`.
            unsafe {
                seek_field_core_bmi(
                    self.cur,
                    &mut self.closed,
                    &mut self.expect_sep,
                    target,
                    target_clean,
                )
            }
        } else {
            seek_field_core(
                self.cur,
                &mut self.closed,
                &mut self.expect_sep,
                target,
                target_clean,
            )
        };
        #[cfg(not(all(
            any(target_arch = "x86_64", target_arch = "x86"),
            target_feature = "sse2"
        )))]
        let seek_res = seek_field_core(
            self.cur,
            &mut self.closed,
            &mut self.expect_sep,
            target,
            target_clean,
        );
        match seek_res {
            Ok(true) => Ok(Some(TokenValue {
                cur: Some(self.cur),
            })),
            Ok(false) => Ok(None),
            Err(e) => Err(tok_err_to_parse(self.cur, e, target, target_clean)),
        }
    }

    /// Scan forward for required field `key`, returning `"Field not found"` if missing.
    #[inline(always)]
    pub fn find_field(&mut self, key: &str) -> Result<TokenValue<'_, 'a, 's>, JsonParseError> {
        let (doc, doc_len, start_tp, start_te) = (
            self.cur.doc,
            self.cur.doc_len,
            self.cur.tok_ptr,
            self.cur.tok_end,
        );
        match self.try_find_field(key)? {
            Some(v) => Ok(v),
            None => Err(cold_field_not_found(doc, doc_len, start_tp, start_te)),
        }
    }

    /// Yield the next `(key, value)` pair sequentially, borrowing `key` zero-copy when clean or
    /// unescaping into `key_buf` when escapes are present. Returns `Ok(None)` at `}`.
    #[inline(always)]
    pub fn next_field_in<'k>(
        &mut self,
        key_buf: &'k mut Vec<u8>,
    ) -> Result<Option<(&'k str, TokenValue<'_, 'a, 's>)>, JsonParseError>
    where
        'a: 'k,
    {
        if self.closed {
            return Ok(None);
        }
        let cur = &mut *self.cur;
        let (dp, te, doc_len) = (cur.doc_ptr, cur.tok_end, cur.doc_len);
        let mut tp = cur.tok_ptr;
        if self.expect_sep {
            if tp >= te {
                cur.tok_ptr = tp;
                self.closed = true;
                return Err(error_at_static(cur.doc, doc_len, "Unterminated object"));
            }
            let sp = unsafe { *tp as usize };
            let sep = unsafe { *dp.add(sp) };
            tp = unsafe { tp.add(1) };
            if sep == b',' {
                self.expect_sep = false;
            } else if sep == b'}' {
                cur.tok_ptr = tp;
                self.closed = true;
                return Ok(None);
            } else {
                cur.tok_ptr = tp;
                self.closed = true;
                return Err(error_at_static(cur.doc, sp, "Expected ',' or '}'"));
            }
        }
        if tp >= te {
            cur.tok_ptr = tp;
            self.closed = true;
            return Err(error_at_static(cur.doc, doc_len, "Unterminated object"));
        }
        let kp = unsafe { *tp as usize };
        if unsafe { *dp.add(kp) } != b'"' {
            cur.tok_ptr = tp;
            self.closed = true;
            return Err(error_at_static(cur.doc, kp, "Expected '\"'"));
        }
        tp = unsafe { tp.add(1) };
        if tp >= te {
            cur.tok_ptr = tp;
            self.closed = true;
            return Err(error_at_static(cur.doc, doc_len, "Unterminated object"));
        }
        let colon_pos = unsafe { *tp as usize };
        if unsafe { *dp.add(colon_pos) } != b':' {
            cur.tok_ptr = tp;
            self.closed = true;
            return Err(error_at_static(cur.doc, colon_pos, "Expected ',' or '}'"));
        }
        cur.tok_ptr = unsafe { tp.add(1) };
        let close = closing_quote_from_next(cur.doc, kp, colon_pos).inspect_err(|_| {
            self.closed = true;
        })?;
        let cs = kp + 1;
        if cur.has_ctrl_error
            && let Some(rel) = find_ctrl_swar(unsafe { cur.doc.get_unchecked(cs..close) })
        {
            self.closed = true;
            return Err(error_at_static(
                cur.doc,
                cs + rel,
                "Unescaped control character in string",
            ));
        }
        let key_str = if cur.has_backslash
            && span_may_have_backslash(cur.bs_block_bits, cs, close)
            && unsafe { ptr_has_backslash(dp.add(cs), dp.add(close)) }
        {
            decode_field_key_escaped_in(cur, cs, close, key_buf).inspect_err(|_| {
                self.closed = true;
            })?
        } else {
            unsafe { str::from_utf8_unchecked(cur.doc.get_unchecked(cs..close)) }
        };
        self.expect_sep = true;
        Ok(Some((
            key_str,
            TokenValue {
                cur: Some(self.cur),
            },
        )))
    }

    /// Yield the next `(DecodedStr, TokenValue)` pair sequentially, preserving the `'a` document
    /// lifetime via [`DecodedStr::Borrowed`] when the key contains no escapes.
    #[allow(dead_code)]
    #[inline(always)]
    pub(crate) fn next_field_decoded<'b>(
        &mut self,
        key_buf: &'b mut Vec<u8>,
    ) -> Result<Option<(DecodedStr<'a, 'b>, TokenValue<'_, 'a, 's>)>, JsonParseError> {
        if self.closed {
            return Ok(None);
        }
        let cur = &mut *self.cur;
        let (dp, te, doc_len) = (cur.doc_ptr, cur.tok_end, cur.doc_len);
        let mut tp = cur.tok_ptr;
        if self.expect_sep {
            if tp >= te {
                cur.tok_ptr = tp;
                self.closed = true;
                return Err(error_at_static(cur.doc, doc_len, "Unterminated object"));
            }
            let sp = unsafe { *tp as usize };
            let sep = unsafe { *dp.add(sp) };
            tp = unsafe { tp.add(1) };
            if sep == b',' {
                self.expect_sep = false;
            } else if sep == b'}' {
                cur.tok_ptr = tp;
                self.closed = true;
                return Ok(None);
            } else {
                cur.tok_ptr = tp;
                self.closed = true;
                return Err(error_at_static(cur.doc, sp, "Expected ',' or '}'"));
            }
        }
        if tp >= te {
            cur.tok_ptr = tp;
            self.closed = true;
            return Err(error_at_static(cur.doc, doc_len, "Unterminated object"));
        }
        let kp = unsafe { *tp as usize };
        if unsafe { *dp.add(kp) } != b'"' {
            cur.tok_ptr = tp;
            self.closed = true;
            return Err(error_at_static(cur.doc, kp, "Expected '\"'"));
        }
        tp = unsafe { tp.add(1) };
        if tp >= te {
            cur.tok_ptr = tp;
            self.closed = true;
            return Err(error_at_static(cur.doc, doc_len, "Unterminated object"));
        }
        let colon_pos = unsafe { *tp as usize };
        if unsafe { *dp.add(colon_pos) } != b':' {
            cur.tok_ptr = tp;
            self.closed = true;
            return Err(error_at_static(cur.doc, colon_pos, "Expected ',' or '}'"));
        }
        cur.tok_ptr = unsafe { tp.add(1) };
        let close = closing_quote_from_next(cur.doc, kp, colon_pos).inspect_err(|_| {
            self.closed = true;
        })?;
        let cs = kp + 1;
        if cur.has_ctrl_error
            && let Some(rel) = find_ctrl_swar(unsafe { cur.doc.get_unchecked(cs..close) })
        {
            self.closed = true;
            return Err(error_at_static(
                cur.doc,
                cs + rel,
                "Unescaped control character in string",
            ));
        }
        let decoded = if cur.has_backslash
            && span_may_have_backslash(cur.bs_block_bits, cs, close)
            && unsafe { ptr_has_backslash(dp.add(cs), dp.add(close)) }
        {
            let s = decode_field_key_escaped_in(cur, cs, close, key_buf).inspect_err(|_| {
                self.closed = true;
            })?;
            DecodedStr::Unescaped(s)
        } else {
            DecodedStr::Borrowed(unsafe {
                str::from_utf8_unchecked(cur.doc.get_unchecked(cs..close))
            })
        };
        self.expect_sep = true;
        Ok(Some((
            decoded,
            TokenValue {
                cur: Some(self.cur),
            },
        )))
    }

    /// Advance to and decode the next object key (`:` included), leaving the underlying cursor
    /// positioned at the unread field value for a subsequent [`Self::current_value`] call.
    #[allow(dead_code)]
    #[inline(always)]
    pub(crate) fn next_key_only<'b>(
        &mut self,
        key_buf: &'b mut Vec<u8>,
    ) -> Result<Option<DecodedStr<'a, 'b>>, JsonParseError> {
        if self.closed {
            return Ok(None);
        }
        let cur = &mut *self.cur;
        let (dp, te, doc_len) = (cur.doc_ptr, cur.tok_end, cur.doc_len);
        let mut tp = cur.tok_ptr;
        if self.expect_sep {
            if tp >= te {
                cur.tok_ptr = tp;
                self.closed = true;
                return Err(error_at_static(cur.doc, doc_len, "Unterminated object"));
            }
            let sp = unsafe { *tp as usize };
            let sep = unsafe { *dp.add(sp) };
            tp = unsafe { tp.add(1) };
            if sep == b',' {
                self.expect_sep = false;
            } else if sep == b'}' {
                cur.tok_ptr = tp;
                self.closed = true;
                return Ok(None);
            } else {
                cur.tok_ptr = tp;
                self.closed = true;
                return Err(error_at_static(cur.doc, sp, "Expected ',' or '}'"));
            }
        }
        if tp >= te {
            cur.tok_ptr = tp;
            self.closed = true;
            return Err(error_at_static(cur.doc, doc_len, "Unterminated object"));
        }
        let kp = unsafe { *tp as usize };
        if unsafe { *dp.add(kp) } != b'"' {
            cur.tok_ptr = tp;
            self.closed = true;
            return Err(error_at_static(cur.doc, kp, "Expected '\"'"));
        }
        tp = unsafe { tp.add(1) };
        if tp >= te {
            cur.tok_ptr = tp;
            self.closed = true;
            return Err(error_at_static(cur.doc, doc_len, "Unterminated object"));
        }
        let colon_pos = unsafe { *tp as usize };
        if unsafe { *dp.add(colon_pos) } != b':' {
            cur.tok_ptr = tp;
            self.closed = true;
            return Err(error_at_static(cur.doc, colon_pos, "Expected ',' or '}'"));
        }
        cur.tok_ptr = unsafe { tp.add(1) };
        let close = closing_quote_from_next(cur.doc, kp, colon_pos).inspect_err(|_| {
            self.closed = true;
        })?;
        let cs = kp + 1;
        if cur.has_ctrl_error
            && let Some(rel) = find_ctrl_swar(unsafe { cur.doc.get_unchecked(cs..close) })
        {
            self.closed = true;
            return Err(error_at_static(
                cur.doc,
                cs + rel,
                "Unescaped control character in string",
            ));
        }
        let decoded = if cur.has_backslash
            && span_may_have_backslash(cur.bs_block_bits, cs, close)
            && unsafe { ptr_has_backslash(dp.add(cs), dp.add(close)) }
        {
            let s = decode_field_key_escaped_in(cur, cs, close, key_buf).inspect_err(|_| {
                self.closed = true;
            })?;
            DecodedStr::Unescaped(s)
        } else {
            DecodedStr::Borrowed(unsafe {
                str::from_utf8_unchecked(cur.doc.get_unchecked(cs..close))
            })
        };
        self.expect_sep = true;
        Ok(Some(decoded))
    }

    /// Borrow the unread [`TokenValue`] immediately following a [`Self::next_key_only`] call.
    #[allow(dead_code)]
    #[inline(always)]
    pub(crate) fn current_value(&mut self) -> TokenValue<'_, 'a, 's> {
        TokenValue {
            cur: Some(self.cur),
        }
    }

    /// Consume the remainder of this object through its closing `}`.
    #[inline(always)]
    pub fn finish(mut self) -> Result<(), JsonParseError> {
        if !self.closed {
            self.closed = true;
            self.cur.skip_to_close();
        }
        Ok(())
    }
}

/// Forward-only cursor inside a JSON array (`[ ... ]`).
///
/// Automatically advances to the matching `]` when dropped.
pub struct ArrayCursor<'c, 'a, 's> {
    cur: &'c mut TokenOndemand<'a, 's>,
    closed: bool,
    expect_sep: bool,
}

impl Drop for ArrayCursor<'_, '_, '_> {
    #[inline(always)]
    fn drop(&mut self) {
        if !self.closed {
            self.cur.skip_to_close();
        }
    }
}

#[cold]
#[inline(never)]
fn parse_f64_pair_cold(
    cur: &TokenOndemand<'_, '_>,
    p0: usize,
    sep: usize,
    p1: usize,
    close: usize,
) -> Option<(f64, f64)> {
    Some((
        cur.parse_f64_at(p0, sep).ok()?,
        cur.parse_f64_at(p1, close).ok()?,
    ))
}

impl<'c, 'a, 's> ArrayCursor<'c, 'a, 's> {
    #[inline(always)]
    pub(crate) fn doc_and_tok(&self) -> (&'a [u8], *const u32, *const u32) {
        (self.cur.doc, self.cur.tok_ptr, self.cur.tok_end)
    }

    /// Mark this cursor done without skipping remaining tokens on drop (useful on early exit).
    #[inline(always)]
    pub fn abandon(mut self) {
        self.closed = true;
    }

    #[inline(always)]
    fn advance_elem(&mut self) -> Result<bool, JsonParseError> {
        if self.closed {
            return Ok(false);
        }
        let cur = &mut *self.cur;
        let (dp, te, doc_len) = (cur.doc_ptr, cur.tok_end, cur.doc_len);
        if self.expect_sep {
            if cur.tok_ptr >= te {
                self.closed = true;
                return Err(cold_err_static(cur.doc, doc_len, "Unterminated array"));
            }
            let sp = unsafe { *cur.tok_ptr as usize };
            let sep = unsafe { *dp.add(sp) };
            cur.tok_ptr = unsafe { cur.tok_ptr.add(1) };
            if sep == b']' {
                self.closed = true;
                return Ok(false);
            }
            if sep != b',' {
                self.closed = true;
                return Err(cold_err_static(cur.doc, sp, "Expected ',' or ']'"));
            }
        } else if cur.tok_ptr >= te {
            self.closed = true;
            return Err(cold_err_static(cur.doc, doc_len, "Unterminated array"));
        }
        self.expect_sep = true;
        Ok(true)
    }

    /// Yield the next element as an unread [`TokenValue`], or `Ok(None)` at `]`.
    #[inline(always)]
    pub fn next_value(&mut self) -> Result<Option<TokenValue<'_, 'a, 's>>, JsonParseError> {
        if !self.advance_elem()? {
            return Ok(None);
        }
        Ok(Some(TokenValue {
            cur: Some(self.cur),
        }))
    }

    /// Skip the next array element directly without constructing a [`TokenValue`], or
    /// return `Ok(false)` at `]`.
    #[inline(always)]
    pub fn skip_next(&mut self) -> Result<bool, JsonParseError> {
        if !self.advance_elem()? {
            return Ok(false);
        }
        self.cur.skip_value();
        Ok(true)
    }

    /// Decode the next array element as a UTF-8 string (borrowing zero-copy from the document
    /// when clean, or unescaping into `buf`), returning `Ok(None)` at `]` and `Ok(Some(None))`
    /// if the element is not a JSON string.
    #[inline(always)]
    pub fn next_str_in<'b>(
        &mut self,
        buf: &'b mut Vec<u8>,
    ) -> Result<Option<Option<&'b str>>, JsonParseError>
    where
        'a: 'b,
    {
        if !self.advance_elem()? {
            return Ok(None);
        }
        TokenValue {
            cur: Some(self.cur),
        }
        .as_str_in(buf)
        .map(Some)
    }

    /// Yield the next element directly as an [`ObjectCursor`], or `Ok(None)` at `]`.
    #[inline(always)]
    pub fn next_object(&mut self) -> Result<Option<ObjectCursor<'_, 'a, 's>>, JsonParseError> {
        if !self.advance_elem()? {
            return Ok(None);
        }
        let cur = &mut *self.cur;
        let pos = unsafe { *cur.tok_ptr as usize };
        if unsafe { *cur.doc_ptr.add(pos) } != b'{' {
            self.closed = true;
            return Err(cold_err_static(cur.doc, pos, "Expected object"));
        }
        cur.tok_ptr = unsafe { cur.tok_ptr.add(1) };
        let empty =
            cur.tok_ptr < cur.tok_end && unsafe { *cur.doc_ptr.add(*cur.tok_ptr as usize) } == b'}';
        if empty {
            cur.tok_ptr = unsafe { cur.tok_ptr.add(1) };
        }
        Ok(Some(ObjectCursor {
            cur: self.cur,
            closed: empty,
            expect_sep: false,
        }))
    }

    /// Yield the next element directly as an [`ArrayCursor`], or `Ok(None)` at `]`.
    #[inline(always)]
    pub fn next_array(&mut self) -> Result<Option<ArrayCursor<'_, 'a, 's>>, JsonParseError> {
        if !self.advance_elem()? {
            return Ok(None);
        }
        let cur = &mut *self.cur;
        let pos = unsafe { *cur.tok_ptr as usize };
        if unsafe { *cur.doc_ptr.add(pos) } != b'[' {
            self.closed = true;
            return Err(cold_err_static(cur.doc, pos, "Expected array"));
        }
        cur.tok_ptr = unsafe { cur.tok_ptr.add(1) };
        let empty =
            cur.tok_ptr < cur.tok_end && unsafe { *cur.doc_ptr.add(*cur.tok_ptr as usize) } == b']';
        if empty {
            cur.tok_ptr = unsafe { cur.tok_ptr.add(1) };
        }
        Ok(Some(ArrayCursor {
            cur: self.cur,
            closed: empty,
            expect_sep: false,
        }))
    }

    /// Parse the next element directly as `f64` without constructing a [`TokenValue`], or
    /// return `Ok(None)` at `]`.
    #[inline(always)]
    pub fn next_f64(&mut self) -> Result<Option<f64>, JsonParseError> {
        if !self.advance_elem()? {
            return Ok(None);
        }
        let cur = &mut *self.cur;
        let pos = unsafe { *cur.tok_ptr as usize };
        let b = unsafe { *cur.doc_ptr.add(pos) };
        if b == b'-' || b.is_ascii_digit() {
            cur.tok_ptr = unsafe { cur.tok_ptr.add(1) };
            let end_bound = unsafe { *cur.tok_ptr as usize };
            return cur.parse_f64_at(pos, end_bound).map(Some).map_err(|e| {
                self.closed = true;
                cold_err_static(cur.doc, pos, e)
            });
        }
        self.closed = true;
        Err(cold_err_unexpected(cur.doc, pos, "number", b))
    }

    /// Parse the next element directly as `u64` without constructing a [`TokenValue`], or
    /// return `Ok(None)` at `]`.
    #[inline(always)]
    pub fn next_u64(&mut self) -> Result<Option<u64>, JsonParseError> {
        if !self.advance_elem()? {
            return Ok(None);
        }
        let cur = &mut *self.cur;
        let pos = unsafe { *cur.tok_ptr as usize };
        let b = unsafe { *cur.doc_ptr.add(pos) };
        if b.is_ascii_digit() {
            cur.tok_ptr = unsafe { cur.tok_ptr.add(1) };
            let end_bound = unsafe { *cur.tok_ptr as usize };
            if let Some(v) = fast_uint_digits(cur.doc, pos, end_bound, 19) {
                return Ok(Some(v));
            }
            match parse_u64_cold(cur.doc, pos, end_bound) {
                Ok(Some(v)) => return Ok(Some(v)),
                Ok(None) => {
                    self.closed = true;
                    return Err(cold_err_static(cur.doc, pos, "Expected u64 integer"));
                }
                Err(e) => {
                    self.closed = true;
                    return Err(e);
                }
            }
        }
        if b == b'-' {
            cur.tok_ptr = unsafe { cur.tok_ptr.add(1) };
            let end_bound = unsafe { *cur.tok_ptr as usize };
            self.closed = true;
            return match parse_u64_cold(cur.doc, pos, end_bound) {
                Ok(Some(v)) => {
                    self.closed = false;
                    Ok(Some(v))
                }
                Ok(None) => Err(cold_err_static(cur.doc, pos, "Expected u64 integer")),
                Err(e) => Err(e),
            };
        }
        self.closed = true;
        Err(cold_err_unexpected(cur.doc, pos, "u64 integer", b))
    }

    /// Parse the next element directly as `i64` without constructing a [`TokenValue`], or
    /// return `Ok(None)` at `]`.
    #[inline(always)]
    pub fn next_i64(&mut self) -> Result<Option<i64>, JsonParseError> {
        if !self.advance_elem()? {
            return Ok(None);
        }
        let cur = &mut *self.cur;
        let pos = unsafe { *cur.tok_ptr as usize };
        let b = unsafe { *cur.doc_ptr.add(pos) };
        if b.is_ascii_digit() {
            cur.tok_ptr = unsafe { cur.tok_ptr.add(1) };
            let end_bound = unsafe { *cur.tok_ptr as usize };
            if let Some(v) = fast_uint_digits(cur.doc, pos, end_bound, 18) {
                return Ok(Some(v as i64));
            }
            match parse_i64_cold(cur.doc, pos, end_bound) {
                Ok(Some(v)) => return Ok(Some(v)),
                Ok(None) => {
                    self.closed = true;
                    return Err(cold_err_static(cur.doc, pos, "Expected i64 integer"));
                }
                Err(e) => {
                    self.closed = true;
                    return Err(e);
                }
            }
        }
        if b == b'-' {
            cur.tok_ptr = unsafe { cur.tok_ptr.add(1) };
            let end_bound = unsafe { *cur.tok_ptr as usize };
            if let Some(v) = fast_uint_digits(cur.doc, pos + 1, end_bound, 18) {
                return Ok(Some(-(v as i64)));
            }
            match parse_i64_cold(cur.doc, pos, end_bound) {
                Ok(Some(v)) => return Ok(Some(v)),
                Ok(None) => {
                    self.closed = true;
                    return Err(cold_err_static(cur.doc, pos, "Expected i64 integer"));
                }
                Err(e) => {
                    self.closed = true;
                    return Err(e);
                }
            }
        }
        self.closed = true;
        Err(cold_err_unexpected(cur.doc, pos, "i64 integer", b))
    }

    #[cold]
    #[inline(never)]
    fn next_f64_pair_slow(&mut self) -> Result<Option<(f64, f64)>, JsonParseError> {
        let cur = &mut *self.cur;
        let pos = cur.at().inspect_err(|_| self.closed = true)?.0;
        let b = unsafe { *cur.doc_ptr.add(pos) };
        if b != b'[' {
            self.closed = true;
            return Err(error_at_static(cur.doc, pos, "Expected array"));
        }
        cur.tok_ptr = unsafe { cur.tok_ptr.add(1) };
        let empty =
            cur.tok_ptr < cur.tok_end && unsafe { *cur.doc_ptr.add(*cur.tok_ptr as usize) } == b']';
        if empty {
            cur.tok_ptr = unsafe { cur.tok_ptr.add(1) };
            self.closed = true;
            return Err(error_at_static(cur.doc, pos, "Expected two coordinates"));
        }
        let read_num = |c: &mut TokenOndemand<'_, '_>| -> Result<f64, JsonParseError> {
            let (p, nb) = c.at()?;
            if nb != b'-' && !nb.is_ascii_digit() {
                return Err(error_at(
                    c.doc,
                    p,
                    format!("Expected number, found '{}'", nb as char),
                ));
            }
            c.tok_ptr = unsafe { c.tok_ptr.add(1) };
            let end_bound = unsafe { *c.tok_ptr as usize };
            parse_number_f64_bounded(c.doc, p, end_bound, false)
                .map_err(|e| error_at_static(c.doc, p, e))
        };
        let x = read_num(cur).inspect_err(|_| self.closed = true)?;
        let (sep_p, sep_b) = cur.at().inspect_err(|_| self.closed = true)?;
        if sep_b != b',' {
            self.closed = true;
            return Err(error_at_static(cur.doc, sep_p, "Expected ',' or ']'"));
        }
        cur.tok_ptr = unsafe { cur.tok_ptr.add(1) };
        let y = read_num(cur).inspect_err(|_| self.closed = true)?;
        let (end_p, end_b) = cur.at().inspect_err(|_| self.closed = true)?;
        if end_b != b']' {
            self.closed = true;
            return Err(error_at_static(cur.doc, end_p, "Expected ',' or ']'"));
        }
        cur.tok_ptr = unsafe { cur.tok_ptr.add(1) };
        Ok(Some((x, y)))
    }

    /// Parse all remaining `[x, y]` float pairs in this array in a single register-resident
    /// pass without constructing intermediate [`ArrayCursor`]s.
    #[inline(always)]
    pub fn for_each_f64_pair<F: FnMut(f64, f64)>(
        &mut self,
        mut f: F,
    ) -> Result<(), JsonParseError> {
        if self.closed {
            return Ok(());
        }
        let cur = &mut *self.cur;
        let (dp, te, doc_len) = (cur.doc_ptr, cur.tok_end, cur.doc_len);
        let mut tp = cur.tok_ptr;
        if self.expect_sep {
            if tp >= te {
                cur.tok_ptr = tp;
                self.closed = true;
                return Err(error_at_static(cur.doc, doc_len, "Unterminated array"));
            }
            let sp = unsafe { *tp as usize };
            let sep = unsafe { *dp.add(sp) };
            tp = unsafe { tp.add(1) };
            if sep == b']' {
                cur.tok_ptr = tp;
                self.closed = true;
                return Ok(());
            }
            if sep != b',' {
                cur.tok_ptr = tp;
                self.closed = true;
                return Err(error_at_static(cur.doc, sp, "Expected ',' or ']'"));
            }
            self.expect_sep = false;
        }
        let (in_bmi, safe_end) = (cur.in_bmi, cur.safe_end);
        while (te as usize).wrapping_sub(tp as usize) >= 24 {
            let p_open = unsafe { *tp as usize };
            let p0 = unsafe { *tp.add(1) as usize };
            let sep = unsafe { *tp.add(2) as usize };
            let p1 = unsafe { *tp.add(3) as usize };
            let close = unsafe { *tp.add(4) as usize };
            let next_sep = unsafe { *tp.add(5) as usize };
            if unsafe { *dp.add(p_open) } != b'['
                || unsafe { *dp.add(sep) } != b','
                || unsafe { *dp.add(close) } != b']'
            {
                break;
            }
            let (x, y) = if in_bmi && close <= safe_end {
                if let (Ok(x), Ok(y)) = unsafe {
                    (
                        parse_number_f64_fast(cur.doc, p0),
                        parse_number_f64_fast(cur.doc, p1),
                    )
                } {
                    (x, y)
                } else {
                    break;
                }
            } else if let Some(pair) = parse_f64_pair_cold(cur, p0, sep, p1, close) {
                pair
            } else {
                break;
            };
            f(x, y);
            let ns = unsafe { *dp.add(next_sep) };
            tp = unsafe { tp.add(6) };
            if ns == b',' {
                continue;
            }
            if ns == b']' {
                cur.tok_ptr = tp;
                self.closed = true;
                return Ok(());
            }
            cur.tok_ptr = unsafe { tp.sub(1) };
            self.closed = true;
            return Err(error_at_static(cur.doc, next_sep, "Expected ',' or ']'"));
        }
        cur.tok_ptr = tp;
        self.expect_sep = false;
        while let Some((x, y)) = self.next_f64_pair()? {
            f(x, y);
        }
        Ok(())
    }

    /// Parse the next element directly as a 2-element float array `[x, y]`, or return
    /// `Ok(None)` at the outer `]`.
    #[inline(always)]
    pub fn next_f64_pair(&mut self) -> Result<Option<(f64, f64)>, JsonParseError> {
        if !self.advance_elem()? {
            return Ok(None);
        }
        let cur = &mut *self.cur;
        let (dp, te) = (cur.doc_ptr, cur.tok_end);
        let tp = cur.tok_ptr;
        if (te as usize).wrapping_sub(tp as usize) < 20 {
            return self.next_f64_pair_slow();
        }
        let p_open = unsafe { *tp as usize };
        if unsafe { *dp.add(p_open) } != b'[' {
            return self.next_f64_pair_slow();
        }
        let p0 = unsafe { *tp.add(1) as usize };
        let b0 = unsafe { *dp.add(p0) };
        if b0 != b'-' && !b0.is_ascii_digit() {
            return self.next_f64_pair_slow();
        }
        let sep = unsafe { *tp.add(2) as usize };
        if unsafe { *dp.add(sep) } != b',' {
            return self.next_f64_pair_slow();
        }
        let p1 = unsafe { *tp.add(3) as usize };
        let b1 = unsafe { *dp.add(p1) };
        if b1 != b'-' && !b1.is_ascii_digit() {
            return self.next_f64_pair_slow();
        }
        let close = unsafe { *tp.add(4) as usize };
        if unsafe { *dp.add(close) } != b']' {
            return self.next_f64_pair_slow();
        }
        let (Ok(x), Ok(y)) = (cur.parse_f64_at(p0, sep), cur.parse_f64_at(p1, close)) else {
            return self.next_f64_pair_slow();
        };
        cur.tok_ptr = unsafe { tp.add(5) };
        Ok(Some((x, y)))
    }
}

#[inline(always)]
pub(crate) fn run_token_ndjson<
    'a,
    const CHECK_UTF8: bool,
    const BMI2: bool,
    const WIN_BYTES: usize,
    F,
>(
    bytes: &'a [u8],
    scratch: &mut ParserScratch,
    mut on_doc: F,
) -> Result<(), JsonParseError>
where
    F: FnMut(TokenValue<'_, 'a, '_>) -> Result<bool, JsonParseError>,
{
    crate::tape::for_each_ndjson_window_bytes(bytes, WIN_BYTES, |win_bytes| {
        crate::index_parser::check_doc_bytes(win_bytes)?;
        if CHECK_UTF8 {
            json_scan::scan_tokens_only_bytes_into(win_bytes, &mut scratch.index);
            if scratch.index.end_in_string {
                return Err(crate::index_parser::unterminated_string_error(
                    win_bytes,
                    &scratch.index,
                ));
            }
            scratch.index.ensure_utf8_valid(win_bytes)?;
        } else {
            json_scan::scan_tokens_only_into(win_bytes, &mut scratch.index);
            if scratch.index.end_in_string {
                return Err(crate::index_parser::unterminated_string_error(
                    win_bytes,
                    &scratch.index,
                ));
            }
        }
        if scratch.index.tokens.is_empty() {
            return Ok(true);
        }
        let mut od = TokenOndemand::from_index(win_bytes, &scratch.index, BMI2);
        while od.tok_ptr < od.tok_end {
            let keep_going = on_doc(TokenValue { cur: Some(&mut od) })?;
            if !keep_going {
                return Ok(false);
            }
        }
        Ok(true)
    })
}

/// Stream all NDJSON documents in `input` using batched Stage-1 token scanning (~16 KiB windows)
/// and pull-style [`TokenValue`] cursors.
pub fn for_each_ndjson_token_batch<'a, F>(
    input: &'a str,
    scratch: &mut ParserScratch,
    on_doc: F,
) -> Result<(), JsonParseError>
where
    F: FnMut(TokenValue<'_, 'a, '_>) -> Result<bool, JsonParseError>,
{
    const NDJSON_WIN: usize = 32 * 1024;
    #[cfg(target_arch = "x86_64")]
    if crate::detect::bmi2_popcnt() {
        #[target_feature(enable = "bmi1,bmi2,lzcnt,popcnt")]
        unsafe fn bmi<'a, F>(
            bytes: &'a [u8],
            scratch: &mut ParserScratch,
            on_doc: F,
        ) -> Result<(), JsonParseError>
        where
            F: FnMut(TokenValue<'_, 'a, '_>) -> Result<bool, JsonParseError>,
        {
            run_token_ndjson::<false, true, NDJSON_WIN, F>(bytes, scratch, on_doc)
        }
        return unsafe { bmi(input.as_bytes(), scratch, on_doc) };
    }
    run_token_ndjson::<false, false, NDJSON_WIN, F>(input.as_bytes(), scratch, on_doc)
}

/// Stream all NDJSON documents in raw UTF-8 `bytes` using batched Stage-1 token scanning with
/// fused SIMD UTF-8 validation per ~32 KiB window, avoiding a whole-buffer UTF-8 pre-pass.
pub fn for_each_ndjson_token_batch_bytes<'a, F>(
    bytes: &'a [u8],
    scratch: &mut ParserScratch,
    on_doc: F,
) -> Result<(), JsonParseError>
where
    F: FnMut(TokenValue<'_, 'a, '_>) -> Result<bool, JsonParseError>,
{
    const NDJSON_WIN: usize = 32 * 1024;
    #[cfg(target_arch = "x86_64")]
    if crate::detect::bmi2_popcnt() {
        #[target_feature(enable = "bmi1,bmi2,lzcnt,popcnt")]
        unsafe fn bmi<'a, F>(
            bytes: &'a [u8],
            scratch: &mut ParserScratch,
            on_doc: F,
        ) -> Result<(), JsonParseError>
        where
            F: FnMut(TokenValue<'_, 'a, '_>) -> Result<bool, JsonParseError>,
        {
            run_token_ndjson::<true, true, NDJSON_WIN, F>(bytes, scratch, on_doc)
        }
        return unsafe { bmi(bytes, scratch, on_doc) };
    }
    run_token_ndjson::<true, false, NDJSON_WIN, F>(bytes, scratch, on_doc)
}

#[cold]
#[inline(never)]
fn decode_field_key_escaped_in<'k>(
    cur: &mut TokenOndemand<'_, '_>,
    cs: usize,
    close: usize,
    key_buf: &'k mut Vec<u8>,
) -> Result<&'k str, JsonParseError> {
    if cur.has_backslash
        && span_may_have_backslash(cur.bs_block_bits, cs, close)
        && let Some(rel) = find_backslash_swar(unsafe { cur.doc.get_unchecked(cs..close) })
    {
        key_buf.clear();
        unsafe {
            unescape_span(cur.doc, cs, close, cs + rel, key_buf)?;
            return Ok(str::from_utf8_unchecked(key_buf.as_slice()));
        }
    }
    Ok("")
}

#[inline]
fn parse_pointer_array_index(seg: &[u8]) -> Option<usize> {
    if seg.is_empty() || (seg.len() > 1 && seg[0] == b'0') {
        return None;
    }
    let mut acc = 0usize;
    for &b in seg {
        let d = b.wrapping_sub(b'0');
        if d > 9 {
            return None;
        }
        acc = acc.checked_mul(10)?.checked_add(usize::from(d))?;
    }
    Some(acc)
}

#[inline(always)]
fn step_pointer(cur: &mut TokenOndemand<'_, '_>, pointer: &str) -> Result<(), JsonParseError> {
    if pointer.is_empty() {
        return Ok(());
    }
    let ptr_bytes = pointer.as_bytes();
    if ptr_bytes[0] != b'/' {
        let pos = cur.at().map_or(cur.doc_len, |(p, _)| p);
        return Err(error_at_static(
            cur.doc,
            pos,
            "JSON Pointer must be empty or start with '/'",
        ));
    }
    let mut seg_buf = String::new();
    let mut seg_start = 1usize;
    while seg_start <= ptr_bytes.len() {
        let rest = &ptr_bytes[seg_start..];
        let seg_len = rest.iter().position(|&b| b == b'/').unwrap_or(rest.len());
        let raw_seg = &rest[..seg_len];
        // SAFETY: split on ASCII `/` preserves UTF-8 boundaries.
        let raw_str = unsafe { str::from_utf8_unchecked(raw_seg) };
        seg_start += seg_len + 1;

        let (val_pos, b) = cur.at()?;
        if b == b'{' {
            let key = if raw_seg.contains(&b'~') {
                crate::index_parser::decode_rfc6901_segment_into(raw_str, &mut seg_buf).map_err(
                    |_| error_at_static(cur.doc, val_pos, "Invalid JSON Pointer escape"),
                )?;
                seg_buf.as_str()
            } else {
                raw_str
            };
            cur.tok_ptr = unsafe { cur.tok_ptr.add(1) };
            if cur.tok_ptr < cur.tok_end
                && unsafe { *cur.doc_ptr.add(*cur.tok_ptr as usize) } == b'}'
            {
                return Err(error_at_static(cur.doc, val_pos, "Field not found"));
            }
            let doc_slice = cur.doc;
            let mut obj = ObjectCursor {
                cur,
                closed: false,
                expect_sep: false,
            };
            let matched = match obj.try_find_field(key)? {
                Some(mut found) => {
                    let _ = found.cur.take();
                    true
                }
                None => false,
            };
            obj.closed = true;
            if !matched {
                return Err(error_at_static(doc_slice, val_pos, "Field not found"));
            }
        } else if b == b'[' {
            let idx = parse_pointer_array_index(raw_seg).ok_or_else(|| {
                error_at_static(cur.doc, val_pos, "Invalid JSON Pointer array index")
            })?;
            cur.tok_ptr = unsafe { cur.tok_ptr.add(1) };
            if cur.tok_ptr >= cur.tok_end {
                return Err(error_at_static(cur.doc, cur.doc_len, "Unterminated array"));
            }
            if unsafe { *cur.doc_ptr.add(*cur.tok_ptr as usize) } == b']' {
                return Err(error_at_static(
                    cur.doc,
                    val_pos,
                    "Array index out of bounds",
                ));
            }
            for _ in 0..idx {
                cur.skip_value();
                if cur.tok_ptr >= cur.tok_end {
                    return Err(error_at_static(cur.doc, cur.doc_len, "Unterminated array"));
                }
                let sp = unsafe { *cur.tok_ptr as usize };
                let sep = unsafe { *cur.doc_ptr.add(sp) };
                cur.tok_ptr = unsafe { cur.tok_ptr.add(1) };
                if sep == b']' {
                    return Err(error_at_static(cur.doc, sp, "Array index out of bounds"));
                }
                if sep != b',' {
                    return Err(error_at_static(cur.doc, sp, "Expected ',' or ']'"));
                }
            }
        } else {
            return Err(error_at_static(
                cur.doc,
                val_pos,
                "Expected object or array",
            ));
        }
    }
    Ok(())
}

#[cold]
#[inline(never)]
fn parse_u64_cold(doc: &[u8], pos: usize, end_bound: usize) -> Result<Option<u64>, JsonParseError> {
    if let Some(v) = fast_uint_digits(doc, pos, end_bound, 19) {
        return Ok(Some(v));
    }
    parse_number_ptr_bounded(doc, pos, end_bound)
        .map(|n| n.as_u64())
        .map_err(|e| error_at_static(doc, pos, e))
}

#[cold]
#[inline(never)]
fn parse_i64_cold(doc: &[u8], pos: usize, end_bound: usize) -> Result<Option<i64>, JsonParseError> {
    parse_number_ptr_bounded(doc, pos, end_bound)
        .map(|n| n.as_i64())
        .map_err(|e| error_at_static(doc, pos, e))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn find_fields_and_early_drop_alignment() {
        let doc = r#"{"statuses":[{"skip":{"a":[1,2,3]},"id":10,"text":"hi \"there\"","retweet_count":7,"extra":true},{"id":20,"text":"ok\nline","retweet_count":65}]}"#;
        let mut sc = ParserScratch::with_capacity(doc.len());
        let mut sbuf = Vec::new();
        let (mut sum_id, mut texts) = (0u64, Vec::new());
        TokenOndemand::with_scratch(doc, &mut sc, |od| {
            let mut root = od.root()?.object()?;
            let mut arr = root.find_field("statuses")?.array()?;
            while let Some(mut tw) = arr.next_object()? {
                sum_id += tw.find_field("id")?.as_u64()?.unwrap();
                let s = tw.find_field("text")?.as_str_in(&mut sbuf)?.unwrap();
                texts.push(String::from(s));
            }
            drop(arr);
            drop(root);
            od.finish()
        })
        .unwrap();
        assert_eq!(sum_id, 30);
        assert_eq!(texts, ["hi \"there\"", "ok\nline"]);
    }

    #[test]
    fn deferred_string_span_and_escaped_key_match() {
        let doc = r#"{"ignored":"v\\1","\u0069d":42,"label":"win\/ok"}"#;
        let mut sc = ParserScratch::with_capacity(doc.len());
        let mut buf = Vec::new();
        let (id, label) = TokenOndemand::with_scratch(doc, &mut sc, |od| {
            let mut obj = od.root()?.object()?;
            let id = obj.find_field("id")?.as_u64()?.unwrap();
            let span = obj.find_field("label")?.raw_string_span()?.unwrap();
            drop(obj);
            od.finish()?;
            let dec = od.decode_string_span(span, &mut buf)?;
            Ok((id, String::from(dec)))
        })
        .unwrap();
        assert_eq!(id, 42);
        assert_eq!(label, "win/ok");
    }

    #[test]
    fn floats_and_arrays_cover_empty_and_next_f64() {
        let doc = r#"{"empty_o":{},"empty_a":[],"coords":[[-0.0,1.5],[-65.613616999999977,43.420273000000009]]}"#;
        let mut sc = ParserScratch::new();
        let mut od = TokenOndemand::from_scratch(doc, &mut sc).unwrap();
        let mut root = od.root().unwrap().object().unwrap();
        assert!(
            root.find_field("empty_o")
                .unwrap()
                .object()
                .unwrap()
                .try_find_field("x")
                .unwrap()
                .is_none()
        );
        assert!(
            root.find_field("empty_a")
                .unwrap()
                .array()
                .unwrap()
                .next_value()
                .unwrap()
                .is_none()
        );
        let mut coords = root.find_field("coords").unwrap().array().unwrap();
        let mut sum = 0.0f64;
        let mut neg_zero = false;
        while let Some(mut pt) = coords.next_array().unwrap() {
            while let Some(v) = pt.next_f64().unwrap() {
                if v == 0.0 && v.is_sign_negative() {
                    neg_zero = true;
                }
                sum += v;
            }
        }
        drop(coords);
        drop(root);
        od.finish().unwrap();
        assert!(neg_zero);
        let want = "-65.613616999999977".parse::<f64>().unwrap()
            + "43.420273000000009".parse::<f64>().unwrap()
            + 1.5;
        assert!((sum - want).abs() < 1e-12);
    }

    #[test]
    fn errors_and_ndjson_batch_multi_window_and_early_stop() {
        let mut nd = String::new();
        for i in 0..800u64 {
            use core::fmt::Write;
            writeln!(nd, r#"{{"idx":{i},"ok":true,"s":"x\\y"}}"#).unwrap();
        }
        let mut sc = ParserScratch::new();
        let mut count = 0u64;
        let mut sum = 0u64;
        let mut sbuf = Vec::new();
        for_each_ndjson_token_batch(&nd, &mut sc, |doc| {
            let mut obj = doc.object()?;
            let idx = obj.find_field("idx")?.as_u64()?.unwrap();
            let s = obj.find_field("s")?.as_str_in(&mut sbuf)?.unwrap();
            assert_eq!(s, "x\\y");
            sum += idx;
            count += 1;
            Ok(count < 500)
        })
        .unwrap();
        assert_eq!(count, 500);
        assert_eq!(sum, 499 * 500 / 2);

        let mut sc2 = ParserScratch::new();
        assert!(
            TokenOndemand::with_scratch("{\"k\":\"bad\x01str\"}", &mut sc2, |od| {
                let mut o = od.root()?.object()?;
                let _ = o.find_field("k")?.as_str()?;
                Ok(())
            })
            .is_err()
        );

        let mut sc3 = ParserScratch::new();
        assert!(
            TokenOndemand::with_scratch(r#"{"a":1}"#, &mut sc3, |od| {
                let mut o = od.root()?.object()?;
                assert!(o.try_find_field("b")?.is_none());
                Ok(())
            })
            .is_ok()
        );
        assert!(
            TokenOndemand::with_scratch(r#"{"a":1}"#, &mut sc3, |od| {
                let mut o = od.root()?.object()?;
                let _ = o.find_field("b")?;
                Ok(())
            })
            .is_err()
        );

        for bad_obj in [r#"{"a":},"b":2}"#, r#"{"a"::,"b":2}"#] {
            assert!(
                TokenOndemand::with_scratch(bad_obj, &mut sc3, |od| {
                    let mut o = od.root()?.object()?;
                    let _ = o.try_find_field("b")?;
                    Ok(())
                })
                .is_err(),
                "{bad_obj}"
            );
        }
        for bad_u64 in [r#"["str"]"#, "[1.5]", "[-1]"] {
            assert!(
                TokenOndemand::with_scratch(bad_u64, &mut sc3, |od| {
                    let mut a = od.root()?.array()?;
                    let _ = a.next_u64()?;
                    Ok(())
                })
                .is_err(),
                "{bad_u64}"
            );
        }
        for bad_i64 in [r#"["str"]"#, "[1.5]", "[9223372036854775808]"] {
            assert!(
                TokenOndemand::with_scratch(bad_i64, &mut sc3, |od| {
                    let mut a = od.root()?.array()?;
                    let _ = a.next_i64()?;
                    Ok(())
                })
                .is_err(),
                "{bad_i64}"
            );
        }
    }

    #[test]
    fn next_f64_pair_handles_coords_neg_zero_and_errors() {
        let doc = r#"{"empty":[],"pts":[[-0.0,1.5],[-65.613616999999977,43.420273000000009]]}"#;
        let mut sc = ParserScratch::with_capacity(doc.len());
        let (sum, neg_zero) = TokenOndemand::with_scratch(doc, &mut sc, |od| {
            let mut root = od.root()?.object()?;
            let mut empty = root.find_field("empty")?.array()?;
            assert!(empty.next_f64_pair()?.is_none());
            drop(empty);
            let mut pts = root.find_field("pts")?.array()?;
            let (mut s, mut nz) = (0.0f64, false);
            while let Some((x, y)) = pts.next_f64_pair()? {
                if x == 0.0 && x.is_sign_negative() {
                    nz = true;
                }
                s += x + y;
            }
            drop(pts);
            drop(root);
            od.finish()?;
            Ok((s, nz))
        })
        .unwrap();
        assert!(neg_zero);
        let want = "-65.613616999999977".parse::<f64>().unwrap()
            + "43.420273000000009".parse::<f64>().unwrap()
            + 1.5;
        assert!((sum - want).abs() < 1e-12);

        for bad in ["[[1.0]]", "[[1.0,2.0,3.0]]", "[[1.0,\"bad\"]]"] {
            let mut bsc = ParserScratch::new();
            assert!(
                TokenOndemand::with_scratch(bad, &mut bsc, |od| {
                    let mut a = od.root()?.array()?;
                    while a.next_f64_pair()?.is_some() {}
                    Ok(())
                })
                .is_err(),
                "{bad}"
            );
            assert!(
                TokenOndemand::with_scratch(bad, &mut bsc, |od| {
                    let mut a = od.root()?.array()?;
                    a.for_each_f64_pair(|_, _| {})
                })
                .is_err(),
                "for_each {bad}"
            );
        }

        let mut sc2 = ParserScratch::with_capacity(doc.len());
        let (fe_sum, fe_nz) = TokenOndemand::with_scratch(doc, &mut sc2, |od| {
            let mut root = od.root()?.object()?;
            let mut empty = root.find_field("empty")?.array()?;
            empty.for_each_f64_pair(|_, _| panic!("unexpected empty item"))?;
            drop(empty);
            let mut pts = root.find_field("pts")?.array()?;
            let (mut s, mut nz) = (0.0f64, false);
            pts.for_each_f64_pair(|x, y| {
                if x == 0.0 && x.is_sign_negative() {
                    nz = true;
                }
                s += x + y;
            })?;
            drop(pts);
            drop(root);
            od.finish()?;
            Ok((s, nz))
        })
        .unwrap();
        assert!(fe_nz);
        assert!((fe_sum - want).abs() < 1e-12);
    }

    #[test]
    fn at_pointer_and_next_field_in_and_next_ints() {
        let doc = r#"{"a~b":{"c/d":[10,-20,{"":99,"x":"ok"}]},"objs":{"k1":{"dtype":"F32","shape":[4,8],"skip":[1,2]},"k2":{"dtype":"I64","shape":[-3,7]}}}"#;
        let mut sc = ParserScratch::with_capacity(doc.len());
        TokenOndemand::with_scratch(doc, &mut sc, |od| {
            let v = od.at_pointer("/a~0b/c~1d/2/")?.as_i64()?.unwrap();
            assert_eq!(v, 99);
            Ok(())
        })
        .unwrap();
        TokenOndemand::with_scratch(doc, &mut sc, |od| {
            let s = od.at_pointer("/a~0b/c~1d/2/x")?.as_str()?.unwrap();
            assert_eq!(s.as_ref(), "ok");
            Ok(())
        })
        .unwrap();
        assert!(
            TokenOndemand::with_scratch("42", &mut sc, |od| {
                assert_eq!(od.at_pointer("")?.as_i64()?, Some(42));
                Ok(())
            })
            .is_ok()
        );
        assert!(
            TokenOndemand::with_scratch(doc, &mut sc, |od| {
                od.at_pointer("/a~0b/c~1d/99")?;
                Ok(())
            })
            .is_err()
        );

        let (mut kbuf1, mut kbuf2, mut vbuf) = (Vec::new(), Vec::new(), Vec::new());
        let mut shapes = Vec::new();
        TokenOndemand::with_scratch(doc, &mut sc, |od| {
            let mut objs = od.at_pointer("/objs")?.object()?;
            while let Some((_k, ov)) = objs.next_field_in(&mut kbuf1)? {
                let mut inner = ov.object()?;
                while let Some((fk, fv)) = inner.next_field_in(&mut kbuf2)? {
                    match fk {
                        "dtype" => {
                            let _ = fv.as_str_in(&mut vbuf)?;
                        }
                        "shape" => {
                            let mut arr = fv.array()?;
                            while let Some(v) = arr.next_i64()? {
                                shapes.push(v);
                            }
                        }
                        _ => fv.skip(),
                    }
                }
            }
            Ok(())
        })
        .unwrap();
        assert_eq!(shapes, [4, 8, -3, 7]);

        let mut sc2 = ParserScratch::new();
        let mut sbuf = Vec::new();
        TokenOndemand::with_scratch(r#"{"a":"hello"}"#, &mut sc2, |od| {
            let bad = StringSpan {
                open: 1,
                close: 999,
            };
            assert!(od.decode_string_span(bad, &mut sbuf).is_err());
            let bad_q = StringSpan { open: 0, close: 6 };
            assert!(od.decode_string_span(bad_q, &mut sbuf).is_err());
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn array_cursor_skip_next_and_next_str_in() {
        let doc = r#"[123,"alpha",{"nested":[1,2]},"beta\"esc",null,99]"#;
        let mut sc = ParserScratch::new();
        let mut buf = Vec::new();
        let out = TokenOndemand::with_scratch(doc, &mut sc, |od| {
            let mut arr = od.root()?.array()?;
            assert!(arr.skip_next()?);
            let s0 = String::from(arr.next_str_in(&mut buf)?.unwrap().unwrap());
            assert!(arr.skip_next()?);
            let s1 = String::from(arr.next_str_in(&mut buf)?.unwrap().unwrap());
            assert_eq!(arr.next_str_in(&mut buf)?, Some(None));
            let last = arr.next_u64()?;
            assert_eq!(arr.next_str_in(&mut buf)?, None);
            assert!(!arr.skip_next()?);
            drop(arr);
            od.finish()?;
            Ok((s0, s1, last))
        })
        .unwrap();
        assert_eq!(out, ("alpha".into(), "beta\"esc".into(), Some(99)));
    }

    #[test]
    fn token_ndjson_batch_bytes_multi_window_utf8_and_errors() {
        let mut raw = Vec::new();
        for i in 0..800u64 {
            raw.extend_from_slice(
                format!(
                    r#"{{"id":{i},"note":"café 日本語😀_{i}","pad":"0123456789abcdef0123456789abcdef"}}"#
                )
                .as_bytes(),
            );
            raw.push(b'\n');
            if i % 100 == 0 {
                raw.extend_from_slice(b"\r\n  \n");
            }
        }
        assert!(raw.len() > 48 * 1024);
        let mut sc = ParserScratch::new();
        let mut sum = 0u64;
        let mut cnt = 0usize;
        for_each_ndjson_token_batch_bytes(&raw, &mut sc, |doc| {
            let mut obj = doc.object()?;
            sum += obj.find_field("id")?.as_u64()?.unwrap();
            cnt += 1;
            Ok(true)
        })
        .unwrap();
        assert_eq!((cnt, sum), (800, (0..800u64).sum()));

        let mut early = 0usize;
        for_each_ndjson_token_batch_bytes(&raw, &mut sc, |_| {
            early += 1;
            Ok(early < 5)
        })
        .unwrap();
        assert_eq!(early, 5);

        assert!(
            for_each_ndjson_token_batch_bytes(b"{\"a\":1}\n   \x80\n", &mut sc, |_| Ok(true))
                .is_err()
        );
        let mut bad = raw.clone();
        bad.extend_from_slice(b"{\"id\":1,\"bad\":\"\xED\xA0\x80\"}\n");
        assert!(for_each_ndjson_token_batch_bytes(&bad, &mut sc, |_| Ok(true)).is_err());
    }
}
