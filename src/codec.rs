// SPDX-License-Identifier: AGPL-3.0-only

//! Zero-dependency typed JSON and NDJSON codec (`no_std + alloc` and `std`).
//!
//! Built over Stage-1 [`TokenOndemand`] and [`CodecWriter`] with a declarative
//! [`derive_json!`] macro and streaming/parallel NDJSON helpers ([`for_each_ndjson`],
//! [`decode_ndjson`], [`decode_ndjson_par`], [`encode_ndjson`], [`encode_ndjson_par`]).
//!
//! ```rust
//! use tanukijson::codec::{from_slice, to_string};
//! use tanukijson::derive_json;
//!
//! derive_json! {
//!     #[derive(Debug, PartialEq)]
//!     pub struct Trade<'a> {
//!         pub id: u64,
//!         pub sym: &'a str,
//!         pub price: f64,
//!         pub tag: Option<&'a str>,
//!     }
//! }
//!
//! let raw = br#"{"id":7,"sym":"TNK","price":42.5,"tag":null}"#;
//! let trade: Trade<'_> = from_slice(raw)?;
//! assert_eq!(trade.sym, "TNK");
//! assert_eq!(trade.tag, None);
//! assert_eq!(to_string(&trade)?, r#"{"id":7,"sym":"TNK","price":42.5,"tag":null}"#);
//! # Ok::<(), tanukijson::CodecError>(())
//! ```

use crate::bpath_prim::fast_push;
use crate::dtoa::{F64_BUF_SLACK, write_f64_pair_ptr, write_f64_raw};
use crate::jsonc::strip_jsonc;
use crate::parser::JsonParseError;
use crate::pool::with_tls_scratch;
use crate::raw_value::RawValue;
#[cfg(all(
    any(target_arch = "x86_64", target_arch = "x86"),
    target_feature = "sse2"
))]
use crate::serialize::MODE_AVX2;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
use crate::serialize::MODE_AVX512;
use crate::serialize::{
    DIGITS2_REF, RawBuf, select_escape_mode, write_comma_nl_indent, write_i64_ptr,
    write_quoted_runtime, write_u64_ptr,
};
use crate::token_ondemand::{
    ArrayCursor, DecodedStr, ObjectCursor, TokenOndemand, TokenValue, run_token_ndjson,
};
use crate::value::Number;
use crate::writer::NonFiniteFloatError;
use alloc::{
    borrow::{Cow, ToOwned},
    boxed::Box,
    collections::{BTreeMap, BTreeSet},
    format,
    rc::Rc,
    string::String,
    sync::Arc,
    vec::Vec,
};
use core::{fmt, hash::Hash, mem::MaybeUninit, str};

/// Error returned by [`tanukijson::codec`](self) serialization and deserialization operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodecError {
    message: String,
    line: usize,
    col: usize,
    byte_offset: usize,
    path: Option<Box<str>>,
}

#[inline]
fn is_simple_ident(s: &str) -> bool {
    let b = s.as_bytes();
    !b.is_empty()
        && (b[0].is_ascii_alphabetic() || b[0] == b'_')
        && b[1..]
            .iter()
            .all(|&c| c.is_ascii_alphanumeric() || c == b'_')
}

impl CodecError {
    /// Construct a custom error without source line/column coordinates.
    #[cold]
    #[inline(never)]
    pub fn custom(msg: impl fmt::Display) -> Self {
        Self {
            message: format!("{msg}"),
            line: 0,
            col: 0,
            byte_offset: 0,
            path: None,
        }
    }

    /// Construct a missing-field deserialization error.
    #[cold]
    #[inline(never)]
    pub fn missing_field(field: &'static str) -> Self {
        Self {
            message: format!("missing required JSON field `{field}`"),
            line: 0,
            col: 0,
            byte_offset: 0,
            path: None,
        }
    }

    /// Construct a non-finite (`NaN` / `±Inf`) floating-point serialization error.
    #[cold]
    #[inline(never)]
    pub fn non_finite_float() -> Self {
        Self {
            message: String::from("JSON does not allow NaN or infinite floating-point numbers"),
            line: 0,
            col: 0,
            byte_offset: 0,
            path: None,
        }
    }

    #[cold]
    #[inline(never)]
    fn msg_static(msg: &'static str) -> Self {
        Self {
            message: String::from(msg),
            line: 0,
            col: 0,
            byte_offset: 0,
            path: None,
        }
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn at_tok(doc: &[u8], tp: *const u32, te: *const u32, msg: &'static str) -> Self {
        let pos = if tp < te {
            unsafe { *tp as usize }
        } else {
            doc.len()
        };
        Self::at_pos(doc, pos, msg)
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn at_pos(doc: &[u8], pos: usize, msg: &'static str) -> Self {
        let clamped = pos.min(doc.len());
        let (line, col) = crate::index_parser::line_col(doc, clamped);
        Self {
            message: String::from(msg),
            line,
            col,
            byte_offset: clamped,
            path: None,
        }
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn at_pos_fmt(doc: &[u8], pos: usize, msg: String) -> Self {
        let clamped = pos.min(doc.len());
        let (line, col) = crate::index_parser::line_col(doc, clamped);
        Self {
            message: msg,
            line,
            col,
            byte_offset: clamped,
            path: None,
        }
    }

    /// Prepend an outer object field step onto the JSONPath diagnostic trail (e.g. `$.orders[3].qty`).
    #[cold]
    #[inline(never)]
    pub fn with_field(mut self, field: &str) -> Self {
        let suffix = self
            .path
            .as_deref()
            .and_then(|p| p.strip_prefix('$'))
            .unwrap_or("");
        let next = if is_simple_ident(field) {
            format!("$.{field}{suffix}")
        } else {
            format!("$[{field:?}]{suffix}")
        };
        self.path = Some(next.into_boxed_str());
        self
    }

    /// Prepend an outer array index step onto the JSONPath diagnostic trail (e.g. `$[3].qty`).
    #[cold]
    #[inline(never)]
    pub fn with_index(mut self, index: usize) -> Self {
        let suffix = self
            .path
            .as_deref()
            .and_then(|p| p.strip_prefix('$'))
            .unwrap_or("");
        self.path = Some(format!("$[{index}]{suffix}").into_boxed_str());
        self
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn shift_window(&mut self, prefix: &[u8], byte_shift: usize) {
        if prefix.is_empty() && byte_shift == 0 {
            return;
        }
        if self.line > 0 {
            let prior_lines = crate::index_parser::count_newlines_fast(prefix);
            if self.line == 1 && !prefix.is_empty() && prefix.last() != Some(&b'\n') {
                let ls = prefix
                    .iter()
                    .rposition(|&b| b == b'\n')
                    .map_or(0, |i| i + 1);
                let extra_cols = prefix[ls..].iter().filter(|&&b| (b & 0xC0) != 0x80).count();
                self.col = self.col.saturating_add(extra_cols);
            }
            self.line = self.line.saturating_add(prior_lines);
        }
        if self.byte_offset > 0 || self.line > 0 {
            self.byte_offset = self.byte_offset.saturating_add(byte_shift);
        }
    }

    /// Human-readable error message.
    #[inline]
    pub fn message(&self) -> &str {
        &self.message
    }

    /// 1-based source line (`0` when not tied to a source offset).
    #[inline]
    pub fn line(&self) -> usize {
        self.line
    }

    /// 1-based source column (`0` when not tied to a source offset).
    #[inline]
    pub fn col(&self) -> usize {
        self.col
    }

    /// 0-based byte offset in the input document (`0` when unknown or at byte 0).
    #[inline]
    pub fn byte_offset(&self) -> usize {
        self.byte_offset
    }

    /// JSONPath trail to the failing field or element (e.g. `Some("$.orders[3].qty")`), if available.
    #[inline]
    pub fn path(&self) -> Option<&str> {
        self.path.as_deref()
    }
}

impl fmt::Display for CodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)?;
        if self.line > 0 {
            write!(f, " at line {}, column {}", self.line, self.col)?;
        }
        if let Some(p) = &self.path {
            write!(f, " (path: {p})")?;
        }
        Ok(())
    }
}

impl core::error::Error for CodecError {}

impl From<JsonParseError> for CodecError {
    #[inline]
    fn from(e: JsonParseError) -> Self {
        Self {
            message: e.message,
            line: e.line,
            col: e.col,
            byte_offset: 0,
            path: None,
        }
    }
}

impl From<NonFiniteFloatError> for CodecError {
    #[inline]
    fn from(_: NonFiniteFloatError) -> Self {
        Self::non_finite_float()
    }
}

/// Zero-size discard target that skips any JSON value (including nested objects/arrays) in one pass.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct IgnoredAny;

/// Zero-copy borrowed raw JSON fragment (`&'a str`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RawJson<'a>(pub &'a str);

impl<'a> RawJson<'a> {
    /// Return the underlying raw JSON slice.
    #[inline(always)]
    pub const fn get(&self) -> &'a str {
        self.0
    }
}

/// Monomorphized JSON writer (`PRETTY = false` compact, `PRETTY = true` 2-space).
pub struct CodecWriter<'a, const PRETTY: bool> {
    raw: RawBuf<'a>,
    depth: usize,
    mode: u8,
}

impl<'a, const PRETTY: bool> CodecWriter<'a, PRETTY> {
    #[inline(always)]
    fn with_mode(out: &'a mut Vec<u8>, extra_hint: usize, mode: u8) -> Self {
        Self {
            raw: RawBuf::with_slack(out, extra_hint.saturating_add(64)),
            depth: 0,
            mode,
        }
    }

    #[cfg(feature = "std")]
    #[inline]
    fn with_sink(
        buf: &'a mut Vec<u8>,
        sink: &'a mut crate::serialize::RawSinkState,
        chunk_cap: usize,
        mode: u8,
    ) -> Self {
        Self {
            raw: RawBuf::with_sink(buf, sink, chunk_cap),
            depth: 0,
            mode,
        }
    }

    #[inline(always)]
    fn finish(self) {
        self.raw.finish();
    }

    #[cfg(feature = "std")]
    #[inline]
    fn finish_writer(self) -> Result<(), CodecError> {
        self.raw
            .finish_writer()
            .map_err(|e| CodecError::custom(format!("I/O write error: {e}")))
    }

    /// Ensure at least `extra` additional bytes of capacity are reserved.
    #[inline(always)]
    pub fn reserve(&mut self, extra: usize) {
        self.raw.ensure(extra);
    }

    /// Write JSON `null`.
    #[inline(always)]
    pub fn write_null(&mut self) {
        self.raw.write_bytes_short(b"null");
    }

    /// Write a JSON boolean (`true` or `false`).
    #[inline(always)]
    pub fn write_bool(&mut self, v: bool) {
        self.raw
            .write_bytes_short(if v { b"true" } else { b"false" });
    }

    /// Write an unsigned 64-bit integer using divisionless `to_bcd8` formatting.
    #[inline(always)]
    pub fn write_u64(&mut self, v: u64) {
        self.raw.write_u64_raw(v);
    }

    /// Write a signed 64-bit integer using divisionless `to_bcd8` formatting.
    #[inline(always)]
    pub fn write_i64(&mut self, v: i64) {
        self.raw.write_i64_raw(v);
    }

    /// Write an unsigned 128-bit integer.
    #[inline]
    pub fn write_u128(&mut self, mut v: u128) {
        if v <= u128::from(u64::MAX) {
            self.raw.write_u64_raw(v as u64);
            return;
        }
        let mut buf = [0u8; 40];
        let mut pos = buf.len();
        while v >= 100 {
            let rem = (v % 100) as usize * 2;
            v /= 100;
            pos -= 2;
            buf[pos..pos + 2].copy_from_slice(&DIGITS2_REF[rem..rem + 2]);
        }
        if v >= 10 {
            let rem = (v as usize) * 2;
            pos -= 2;
            buf[pos..pos + 2].copy_from_slice(&DIGITS2_REF[rem..rem + 2]);
        } else {
            pos -= 1;
            buf[pos] = b'0' + (v as u8);
        }
        self.raw.write_bytes_short(&buf[pos..]);
    }

    /// Write a signed 128-bit integer.
    #[inline]
    pub fn write_i128(&mut self, v: i128) {
        if let Ok(v64) = i64::try_from(v) {
            self.raw.write_i64_raw(v64);
            return;
        }
        if v < 0 {
            self.raw.write_byte(b'-');
        }
        self.write_u128(v.unsigned_abs());
    }

    /// Write a finite `f64` in shortest-roundtrip decimal, returning an error on `NaN` or `±Inf`.
    #[inline(always)]
    pub fn write_f64(&mut self, v: f64) -> Result<(), CodecError> {
        if !v.is_finite() {
            return Err(CodecError::non_finite_float());
        }
        self.raw.write_f64_raw(v);
        Ok(())
    }

    /// Write a UTF-8 string with SIMD/SWAR JSON quoting and escaping.
    #[inline(always)]
    pub fn write_str(&mut self, s: &str) {
        // SAFETY: `self.mode` is selected by `select_escape_mode()` after runtime CPU detection.
        unsafe { write_quoted_runtime::<false>(&mut self.raw, s, self.mode) };
    }

    /// Write a pre-validated raw JSON fragment verbatim.
    #[inline(always)]
    pub fn write_raw_json(&mut self, raw_json: &str) {
        self.raw.write_bytes_short(raw_json.as_bytes());
    }

    /// Write a sequence of items as a JSON array `[...]`.
    #[inline]
    pub fn write_seq<I, T>(&mut self, iter: I) -> Result<(), CodecError>
    where
        I: IntoIterator<Item = T>,
        T: JsonSerialize,
    {
        let mut it = iter.into_iter();
        let Some(first) = it.next() else {
            self.raw.write_bytes_short(b"[]");
            return Ok(());
        };
        self.raw.write_byte(b'[');
        if PRETTY {
            self.depth += 1;
            write_comma_nl_indent(&mut self.raw, false, self.depth);
        }
        first.json_serialize(self)?;
        for item in it {
            if PRETTY {
                write_comma_nl_indent(&mut self.raw, true, self.depth);
            } else {
                self.raw.write_byte(b',');
            }
            item.json_serialize(self)?;
        }
        if PRETTY {
            self.depth -= 1;
            write_comma_nl_indent(&mut self.raw, false, self.depth);
        }
        self.raw.write_byte(b']');
        Ok(())
    }

    /// Write key-value entries as a JSON object `{...}`.
    #[inline]
    pub fn write_map<'m, I, K, V>(&mut self, iter: I) -> Result<(), CodecError>
    where
        I: IntoIterator<Item = (&'m K, &'m V)>,
        K: JsonMapKeyEncode + 'm + ?Sized,
        V: JsonSerialize + 'm + ?Sized,
    {
        let mut it = iter.into_iter();
        let Some((k0, v0)) = it.next() else {
            self.raw.write_bytes_short(b"{}");
            return Ok(());
        };
        self.raw.write_byte(b'{');
        if PRETTY {
            self.depth += 1;
            write_comma_nl_indent(&mut self.raw, false, self.depth);
        }
        k0.encode_map_key(self)?;
        if PRETTY {
            self.raw.write_byte(b' ');
        }
        v0.json_serialize(self)?;
        for (k, v) in it {
            if PRETTY {
                write_comma_nl_indent(&mut self.raw, true, self.depth);
            } else {
                self.raw.write_byte(b',');
            }
            k.encode_map_key(self)?;
            if PRETTY {
                self.raw.write_byte(b' ');
            }
            v.json_serialize(self)?;
        }
        if PRETTY {
            self.depth -= 1;
            write_comma_nl_indent(&mut self.raw, false, self.depth);
        }
        self.raw.write_byte(b'}');
        Ok(())
    }

    #[inline(always)]
    fn write_dynamic_key(&mut self, s: &str) {
        // SAFETY: `self.mode` is selected by `select_escape_mode()`.
        unsafe { write_quoted_runtime::<true>(&mut self.raw, s, self.mode) };
    }

    #[doc(hidden)]
    #[inline(always)]
    pub fn __struct_empty(&mut self) {
        self.raw.write_bytes_short(b"{}");
    }

    #[doc(hidden)]
    #[inline(always)]
    pub fn __struct_field_first(&mut self, compact_lit: &[u8], pretty_lit: &[u8]) {
        if !PRETTY {
            self.raw.write_bytes_with_slack(compact_lit, 48);
        } else {
            self.raw.write_byte(b'{');
            self.depth += 1;
            write_comma_nl_indent(&mut self.raw, false, self.depth);
            self.raw.write_bytes_short(pretty_lit);
        }
    }

    #[doc(hidden)]
    #[inline(always)]
    pub fn __struct_field_next(&mut self, compact_lit: &[u8], pretty_lit: &[u8]) {
        if !PRETTY {
            self.raw.write_bytes_with_slack(compact_lit, 48);
        } else {
            write_comma_nl_indent(&mut self.raw, true, self.depth);
            self.raw.write_bytes_short(pretty_lit);
        }
    }

    #[doc(hidden)]
    #[inline(always)]
    pub fn __struct_end(&mut self) {
        if !PRETTY {
            self.raw.write_byte(b'}');
        } else {
            self.depth -= 1;
            write_comma_nl_indent(&mut self.raw, false, self.depth);
            self.raw.write_byte(b'}');
        }
    }

    #[doc(hidden)]
    #[inline(always)]
    pub fn __tuple_open(&mut self) {
        self.raw.write_byte(b'[');
        if PRETTY {
            self.depth += 1;
            write_comma_nl_indent(&mut self.raw, false, self.depth);
        }
    }

    #[doc(hidden)]
    #[inline(always)]
    pub fn __tuple_sep(&mut self) {
        if PRETTY {
            write_comma_nl_indent(&mut self.raw, true, self.depth);
        } else {
            self.raw.write_byte(b',');
        }
    }

    #[doc(hidden)]
    #[inline(always)]
    pub fn __tuple_close(&mut self) {
        if PRETTY {
            self.depth -= 1;
            write_comma_nl_indent(&mut self.raw, false, self.depth);
        }
        self.raw.write_byte(b']');
    }
}

/// Zero-copy Stage-1 pull reader positioned at a single JSON value.
pub struct CodecReader<'c, 'de, 's, 'b> {
    val: TokenValue<'c, 'de, 's>,
    scratch: &'b mut Vec<u8>,
}

impl<'c, 'de, 's, 'b> CodecReader<'c, 'de, 's, 'b> {
    #[inline(always)]
    fn new(val: TokenValue<'c, 'de, 's>, scratch: &'b mut Vec<u8>) -> Self {
        Self { val, scratch }
    }

    #[inline(always)]
    pub(crate) fn pos_err(&self, msg: &'static str) -> CodecError {
        let (doc, tp, te) = self.val.doc_and_tok();
        CodecError::at_tok(doc, tp, te, msg)
    }

    /// Peek the first byte of the unread JSON value without consuming it.
    #[inline(always)]
    pub fn peek_byte(&self) -> Result<u8, CodecError> {
        self.val.peek_byte().map_err(CodecError::from)
    }

    /// Return `true` if the current JSON value starts with `null` (without consuming it).
    #[inline(always)]
    pub fn is_null(&self) -> Result<bool, CodecError> {
        self.val.is_null().map_err(CodecError::from)
    }

    /// Skip this JSON value (and any nested subtree) in one SIMD/MLP token-skip call.
    #[inline(always)]
    pub fn skip(self) {
        self.val.skip();
    }

    /// Consume and validate a `null` literal.
    #[inline(always)]
    pub fn read_null(self) -> Result<(), CodecError> {
        self.val.expect_null().map_err(CodecError::from)
    }

    /// Consume a boolean literal.
    #[inline(always)]
    pub fn read_bool(self) -> Result<bool, CodecError> {
        let (doc, tp, te) = self.val.doc_and_tok();
        match self.val.as_bool()? {
            Some(v) => Ok(v),
            None => Err(CodecError::at_tok(doc, tp, te, "expected JSON boolean")),
        }
    }

    /// Consume an unsigned 64-bit integer.
    #[inline(always)]
    pub fn read_u64(self) -> Result<u64, CodecError> {
        let (doc, tp, te) = self.val.doc_and_tok();
        match self.val.as_u64()? {
            Some(v) => Ok(v),
            None => Err(CodecError::at_tok(
                doc,
                tp,
                te,
                "expected 64-bit unsigned integer",
            )),
        }
    }

    /// Consume a signed 64-bit integer.
    #[inline(always)]
    pub fn read_i64(self) -> Result<i64, CodecError> {
        let (doc, tp, te) = self.val.doc_and_tok();
        match self.val.as_i64()? {
            Some(v) => Ok(v),
            None => Err(CodecError::at_tok(
                doc,
                tp,
                te,
                "expected 64-bit signed integer",
            )),
        }
    }

    /// Consume an unsigned 128-bit integer.
    #[inline]
    pub fn read_u128(self) -> Result<u128, CodecError> {
        let (doc, tp, te) = self.val.doc_and_tok();
        let raw = self.val.raw_slice()?;
        raw.parse::<u128>()
            .map_err(|_| CodecError::at_tok(doc, tp, te, "expected 128-bit unsigned integer"))
    }

    /// Consume a signed 128-bit integer.
    #[inline]
    pub fn read_i128(self) -> Result<i128, CodecError> {
        let (doc, tp, te) = self.val.doc_and_tok();
        let raw = self.val.raw_slice()?;
        raw.parse::<i128>()
            .map_err(|_| CodecError::at_tok(doc, tp, te, "expected 128-bit signed integer"))
    }

    /// Consume an IEEE-754 `f64` number.
    #[inline(always)]
    pub fn read_f64(self) -> Result<f64, CodecError> {
        let (doc, tp, te) = self.val.doc_and_tok();
        match self.val.as_f64()? {
            Some(v) => Ok(v),
            None => Err(CodecError::at_tok(
                doc,
                tp,
                te,
                "expected floating-point number",
            )),
        }
    }

    /// Borrow a zero-copy `&'de str` straight from the input slice (no scratch touch).
    ///
    /// Returns an error if the JSON string contains backslash escapes; use `Cow<'de, str>` or
    /// `String` for fields that may contain escape sequences.
    #[inline(always)]
    pub fn read_borrowed_str(self) -> Result<&'de str, CodecError> {
        let (doc, tp, te) = self.val.doc_and_tok();
        match self.val.into_borrowed_str_only()? {
            Ok(s) => Ok(s),
            Err(true) => Err(CodecError::at_tok(
                doc,
                tp,
                te,
                "cannot borrow escaped JSON string as &str; use Cow<str> or String",
            )),
            Err(false) => Err(CodecError::at_tok(doc, tp, te, "expected JSON string")),
        }
    }

    /// Read a JSON string into `Cow<'de, str>`, borrowing zero-copy when unescaped.
    #[inline(always)]
    pub fn read_cow_str(self) -> Result<Cow<'de, str>, CodecError> {
        let (doc, tp, te) = self.val.doc_and_tok();
        match self.val.as_str()? {
            Some(c) => Ok(c),
            None => Err(CodecError::at_tok(doc, tp, te, "expected JSON string")),
        }
    }

    /// Read a JSON string into an owned `String`.
    #[inline(always)]
    pub fn read_string(self) -> Result<String, CodecError> {
        let (doc, tp, te) = self.val.doc_and_tok();
        match self.val.decode_str_ref(self.scratch)? {
            Some(DecodedStr::Borrowed(s) | DecodedStr::Unescaped(s)) => Ok(s.to_owned()),
            None => Err(CodecError::at_tok(doc, tp, te, "expected JSON string")),
        }
    }

    /// Borrow the exact raw JSON source slice of this value without building a DOM.
    #[inline(always)]
    pub fn read_raw_json(self) -> Result<&'de str, CodecError> {
        self.val.raw_slice().map_err(CodecError::from)
    }

    /// Access the underlying Stage-1 [`TokenValue`] and reusable scratch buffer for custom decoders.
    #[inline(always)]
    pub fn into_parts(self) -> (TokenValue<'c, 'de, 's>, &'b mut Vec<u8>) {
        (self.val, self.scratch)
    }

    #[doc(hidden)]
    #[inline]
    pub fn __doc_and_pos(&self) -> (&'de [u8], usize) {
        let (doc, tp, te) = self.val.doc_and_tok();
        let pos = if tp < te {
            unsafe { *tp as usize }
        } else {
            doc.len()
        };
        (doc, pos)
    }

    #[doc(hidden)]
    #[inline]
    pub fn __pos_err(&self, msg: &'static str) -> CodecError {
        self.pos_err(msg)
    }

    #[doc(hidden)]
    #[inline]
    pub fn __unknown_variant(&self, tag: &str) -> CodecError {
        let (doc, tp, te) = self.val.doc_and_tok();
        let pos = if tp < te {
            unsafe { *tp as usize }
        } else {
            doc.len()
        };
        CodecError::at_pos_fmt(doc, pos, format!("unknown enum variant `{tag}`"))
    }

    #[doc(hidden)]
    #[inline(always)]
    pub fn __begin_object(
        self,
    ) -> Result<(CodecObjectCursor<'c, 'de, 's>, &'b mut Vec<u8>), CodecError> {
        let obj = self.val.object()?;
        Ok((CodecObjectCursor { obj }, self.scratch))
    }

    #[doc(hidden)]
    #[inline]
    #[allow(clippy::type_complexity)]
    pub fn __begin_tagged_object(
        self,
        quoted_tag_colon: &[u8],
        tag_name: &'static str,
    ) -> Result<
        (
            Cow<'de, str>,
            CodecTaggedObject<'c, 'de, 's>,
            &'b mut Vec<u8>,
            usize,
            &'de [u8],
        ),
        CodecError,
    > {
        let (doc, start_tp, te) = self.val.doc_and_tok();
        let obj_pos = if start_tp < te {
            unsafe { *start_tp as usize }
        } else {
            doc.len()
        };
        // Fork cursor at `{` before consuming `self.val` in case `$tag` is not the first key.
        let forked = unsafe { self.val.fork_cur_at(start_tp) };
        let (mut obj, scratch) = self.__begin_object()?;
        let first_tag = obj
            .__try_first(quoted_tag_colon)
            .map(|tag_val| tag_val.__with_scratch(&mut *scratch).read_cow_str());
        if let Some(res) = first_tag {
            let tag = res.map_err(|e| e.with_field(tag_name))?;
            return Ok((tag, CodecTaggedObject::First(obj), scratch, obj_pos, doc));
        }
        let mut kb = Vec::new();
        let mut found_tag: Option<Cow<'de, str>> = None;
        while let Some((k, v)) = obj.__next_field(&mut kb)? {
            if k == tag_name {
                found_tag = Some(
                    v.__with_scratch(&mut *scratch)
                        .read_cow_str()
                        .map_err(|e| e.with_field(tag_name))?,
                );
            } else {
                v.skip();
            }
        }
        let tag = found_tag.ok_or_else(|| {
            CodecError::at_pos_fmt(
                doc,
                obj_pos,
                format!("missing required enum tag field `{tag_name}`"),
            )
        })?;
        Ok((
            tag,
            CodecTaggedObject::Rewind(forked),
            scratch,
            obj_pos,
            doc,
        ))
    }
}

#[doc(hidden)]
pub enum CodecTaggedObject<'c, 'de, 's> {
    First(CodecObjectCursor<'c, 'de, 's>),
    Rewind(TokenOndemand<'de, 's>),
}

impl<'c, 'de, 's> CodecTaggedObject<'c, 'de, 's> {
    #[inline]
    pub fn __unknown_err(doc: &[u8], pos: usize, tag: &str) -> CodecError {
        CodecError::at_pos_fmt(doc, pos, format!("unknown enum variant `{tag}`"))
    }
}

#[doc(hidden)]
pub struct CodecValue<'c, 'de, 's> {
    val: TokenValue<'c, 'de, 's>,
}

impl<'c, 'de, 's> CodecValue<'c, 'de, 's> {
    #[inline(always)]
    pub fn __with_scratch<'b>(self, scratch: &'b mut Vec<u8>) -> CodecReader<'c, 'de, 's, 'b> {
        CodecReader {
            val: self.val,
            scratch,
        }
    }

    #[inline(always)]
    pub fn skip(self) {
        self.val.skip();
    }
}

#[doc(hidden)]
pub struct CodecObjectCursor<'c, 'de, 's> {
    obj: ObjectCursor<'c, 'de, 's>,
}

impl<'c, 'de, 's> CodecObjectCursor<'c, 'de, 's> {
    #[inline]
    pub fn __from_ondemand(od: &'c mut TokenOndemand<'de, 's>) -> Result<Self, CodecError> {
        let obj = od.root()?.object()?;
        Ok(Self { obj })
    }

    #[inline]
    pub fn __doc_and_pos(&self) -> (&'de [u8], usize) {
        let (doc, tp, te) = self.obj.doc_and_tok();
        let pos = if tp < te {
            unsafe { *tp as usize }
        } else {
            doc.len()
        };
        (doc, pos)
    }

    #[inline]
    pub fn __pos_err(&self, msg: &'static str) -> CodecError {
        let (doc, tp, te) = self.obj.doc_and_tok();
        CodecError::at_tok(doc, tp, te, msg)
    }

    #[inline]
    pub fn __pos_err_fmt(&self, msg: String) -> CodecError {
        let (doc, tp, te) = self.obj.doc_and_tok();
        let pos = if tp < te {
            unsafe { *tp as usize }
        } else {
            doc.len()
        };
        CodecError::at_pos_fmt(doc, pos, msg)
    }

    #[inline(always)]
    pub fn __try_first(&mut self, quoted_colon: &[u8]) -> Option<CodecValue<'_, 'de, 's>> {
        self.obj
            .try_expect_first_key_colon(quoted_colon)
            .map(|val| CodecValue { val })
    }

    #[inline(always)]
    pub fn __try_next(&mut self, quoted_colon: &[u8]) -> Option<CodecValue<'_, 'de, 's>> {
        self.obj
            .try_expect_next_key_colon(quoted_colon)
            .map(|val| CodecValue { val })
    }

    #[inline(always)]
    pub fn __try_close(&mut self) -> bool {
        self.obj.try_expect_close()
    }

    #[inline(always)]
    pub fn __next_field<'k>(
        &mut self,
        key_buf: &'k mut Vec<u8>,
    ) -> Result<Option<(&'k str, CodecValue<'_, 'de, 's>)>, CodecError>
    where
        'de: 'k,
    {
        match self.obj.next_field_in(key_buf)? {
            Some((k, val)) => Ok(Some((k, CodecValue { val }))),
            None => Ok(None),
        }
    }
}

#[doc(hidden)]
#[inline(always)]
pub fn __new_vec() -> Vec<u8> {
    Vec::new()
}

/// Zero-dependency high-throughput JSON serialization trait.
pub trait JsonSerialize {
    /// Compile-time lower bound on compact JSON byte length for upfront buffer reservation.
    const MIN_JSON_BYTES: usize = 1;

    /// Runtime byte-length estimate for single-allocation serialization.
    #[inline(always)]
    fn byte_hint(&self) -> usize {
        Self::MIN_JSON_BYTES
    }

    /// Serialize `self` into [`CodecWriter`].
    fn json_serialize<const PRETTY: bool>(
        &self,
        w: &mut CodecWriter<'_, PRETTY>,
    ) -> Result<(), CodecError>;

    #[doc(hidden)]
    #[inline(always)]
    fn __as_f64(&self) -> Option<f64> {
        None
    }

    /// Specialized slice serialization hook (overridden for batched `f64`, `u64`, `i64`, and `[f64; 2]` / `(f64, f64)` arrays).
    #[inline]
    fn json_serialize_slice<const PRETTY: bool>(
        items: &[Self],
        w: &mut CodecWriter<'_, PRETTY>,
    ) -> Result<(), CodecError>
    where
        Self: Sized,
    {
        if items.is_empty() {
            w.raw.write_bytes_short(b"[]");
            return Ok(());
        }
        if !PRETTY {
            w.reserve(2 + items.len().saturating_mul(Self::MIN_JSON_BYTES + 1));
            w.raw.write_byte(b'[');
            items[0].json_serialize(w)?;
            for item in &items[1..] {
                w.raw.write_byte(b',');
                item.json_serialize(w)?;
            }
            w.raw.write_byte(b']');
            return Ok(());
        }
        w.write_seq(items)
    }
}

/// Zero-dependency high-throughput JSON deserialization trait supporting zero-copy `&'de str` borrowing.
pub trait JsonDeserialize<'de>: Sized {
    /// Deserialize `Self` from a Stage-1 [`CodecReader`].
    fn json_deserialize(r: CodecReader<'_, 'de, '_, '_>) -> Result<Self, CodecError>;

    /// Fallback invoked when `field` is omitted from a JSON object (returns `Ok(None)` for `Option<T>`).
    #[cold]
    #[inline(never)]
    fn json_missing(field: &'static str) -> Result<Self, CodecError> {
        Err(CodecError::missing_field(field))
    }

    #[doc(hidden)]
    #[inline(always)]
    fn __from_f64(v: f64) -> Option<Self> {
        let _ = v;
        None
    }

    /// Specialized `Vec<Self>` deserialization hook (overridden for tight `Vec<f64>`, `Vec<u64>`, `Vec<i64>`, `Vec<[f64; 2]>`, and `Vec<(f64, f64)>` loops).
    #[inline]
    fn json_deserialize_vec(r: CodecReader<'_, 'de, '_, '_>) -> Result<Vec<Self>, CodecError> {
        let (val, scratch) = r.into_parts();
        let mut arr = val.array()?;
        let mut out = Vec::new();
        let mut idx = 0usize;
        while let Some(elem) = arr.next_value()? {
            let v = Self::json_deserialize(CodecReader::new(elem, scratch))
                .map_err(|e| e.with_index(idx))?;
            fast_push(&mut out, v);
            idx += 1;
        }
        Ok(out)
    }
}

/// Trait for map keys when serializing `BTreeMap` / `HashMap` as JSON objects.
pub trait JsonMapKeyEncode {
    /// Encode `self` as a quoted JSON object key followed by `:`.
    fn encode_map_key<const PRETTY: bool>(
        &self,
        w: &mut CodecWriter<'_, PRETTY>,
    ) -> Result<(), CodecError>;
}

/// Decoded JSON object key passed to [`JsonMapKey::decode_map_key`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MapKeyStr<'de, 'b> {
    /// Unescaped key borrowed zero-copy directly from the input slice (`'de`).
    Borrowed(&'de str),
    /// Key containing JSON escape sequences decoded into a temporary scratch buffer (`'b`).
    Unescaped(&'b str),
}

impl<'de, 'b> MapKeyStr<'de, 'b> {
    /// Borrow the decoded key as `&str` regardless of whether it was borrowed or unescaped.
    #[inline(always)]
    pub const fn as_str(&self) -> &str {
        match *self {
            Self::Borrowed(s) => s,
            Self::Unescaped(s) => s,
        }
    }
}

/// Trait for map keys when deserializing JSON objects into `BTreeMap` / `HashMap`.
pub trait JsonMapKey<'de>: Sized {
    /// Convert a decoded JSON object key into `Self`.
    fn decode_map_key(decoded: MapKeyStr<'de, '_>) -> Result<Self, CodecError>;
}

/// Deserialize `T` from a UTF-8 `&'de str`, borrowing `&'de str` fields zero-copy.
#[inline]
pub fn from_str<'de, T: JsonDeserialize<'de>>(input: &'de str) -> Result<T, CodecError> {
    let mut err_slot: Option<CodecError> = None;
    let mut scratch_str = Vec::new();
    let res = with_tls_scratch(|sc| {
        TokenOndemand::with_scratch(input, sc, |od| {
            let root = od.root()?;
            match T::json_deserialize(CodecReader::new(root, &mut scratch_str)) {
                Ok(v) => {
                    od.finish()?;
                    Ok(Some(v))
                }
                Err(e) => {
                    err_slot = Some(e);
                    Ok(None)
                }
            }
        })
    });
    match res {
        Ok(Some(v)) => Ok(v),
        Ok(None) => {
            Err(err_slot.unwrap_or_else(|| CodecError::msg_static("deserialization failed")))
        }
        Err(e) => Err(CodecError::from(e)),
    }
}

/// Deserialize `T` from raw UTF-8 `bytes` with fused Stage-1 Keiser-Lemire SIMD UTF-8 validation,
/// borrowing `&'de str` fields zero-copy.
#[inline]
pub fn from_slice<'de, T: JsonDeserialize<'de>>(bytes: &'de [u8]) -> Result<T, CodecError> {
    let mut err_slot: Option<CodecError> = None;
    let mut scratch_str = Vec::new();
    let res = with_tls_scratch(|sc| {
        TokenOndemand::with_bytes_scratch(bytes, sc, |od| {
            let root = od.root()?;
            match T::json_deserialize(CodecReader::new(root, &mut scratch_str)) {
                Ok(v) => {
                    od.finish()?;
                    Ok(Some(v))
                }
                Err(e) => {
                    err_slot = Some(e);
                    Ok(None)
                }
            }
        })
    });
    match res {
        Ok(Some(v)) => Ok(v),
        Ok(None) => {
            Err(err_slot.unwrap_or_else(|| CodecError::msg_static("deserialization failed")))
        }
        Err(e) => Err(CodecError::from(e)),
    }
}

/// Strip JSONC comments, UTF-8 BOM, and trailing commas from `src` and deserialize into an owned `T`.
#[inline]
pub fn from_jsonc_str<T: for<'de> JsonDeserialize<'de>>(src: &str) -> Result<T, CodecError> {
    let plain = strip_jsonc(src)?;
    from_str(&plain)
}

/// Validate UTF-8, strip JSONC comments/BOM/trailing commas from `bytes`, and deserialize into an owned `T`.
#[inline]
pub fn from_jsonc_slice<T: for<'de> JsonDeserialize<'de>>(bytes: &[u8]) -> Result<T, CodecError> {
    let src = crate::utf8::validate_utf8_str(bytes)?;
    from_jsonc_str(src)
}

/// Serialize `value` as compact JSON into `out` inside a single whole-pass SIMD region.
#[inline]
pub fn to_vec_into<T: JsonSerialize + ?Sized>(
    value: &T,
    out: &mut Vec<u8>,
) -> Result<(), CodecError> {
    let hint = value.byte_hint();
    let mode = select_escape_mode();
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if mode == MODE_AVX512 {
        #[target_feature(enable = "avx512f,avx512bw,avx512vl,bmi1,bmi2,lzcnt,popcnt,avx2")]
        unsafe fn run_512<T: JsonSerialize + ?Sized>(
            val: &T,
            out: &mut Vec<u8>,
            hint: usize,
        ) -> Result<(), CodecError> {
            let mut w = CodecWriter::<false>::with_mode(out, hint, MODE_AVX512);
            val.json_serialize(&mut w)?;
            w.finish();
            Ok(())
        }
        return unsafe { run_512(value, out, hint) };
    }
    #[cfg(all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ))]
    if mode == MODE_AVX2 {
        #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
        unsafe fn run_avx2<T: JsonSerialize + ?Sized>(
            val: &T,
            out: &mut Vec<u8>,
            hint: usize,
        ) -> Result<(), CodecError> {
            let mut w = CodecWriter::<false>::with_mode(out, hint, MODE_AVX2);
            val.json_serialize(&mut w)?;
            w.finish();
            Ok(())
        }
        return unsafe { run_avx2(value, out, hint) };
    }
    let mut w = CodecWriter::<false>::with_mode(out, hint, mode);
    value.json_serialize(&mut w)?;
    w.finish();
    Ok(())
}

/// Serialize `value` as 2-space pretty-printed JSON into `out`.
#[inline]
pub fn to_vec_pretty_into<T: JsonSerialize + ?Sized>(
    value: &T,
    out: &mut Vec<u8>,
) -> Result<(), CodecError> {
    let hint = value.byte_hint().saturating_mul(2);
    let mode = select_escape_mode();
    let mut w = CodecWriter::<true>::with_mode(out, hint, mode);
    value.json_serialize(&mut w)?;
    w.finish();
    Ok(())
}

/// Serialize `value` as a compact JSON `Vec<u8>`.
#[inline]
pub fn to_vec<T: JsonSerialize + ?Sized>(value: &T) -> Result<Vec<u8>, CodecError> {
    let mut out = Vec::with_capacity(value.byte_hint().saturating_add(64));
    to_vec_into(value, &mut out)?;
    Ok(out)
}

/// Serialize `value` as a 2-space pretty-printed JSON `Vec<u8>`.
#[inline]
pub fn to_vec_pretty<T: JsonSerialize + ?Sized>(value: &T) -> Result<Vec<u8>, CodecError> {
    let mut out = Vec::with_capacity(value.byte_hint().saturating_mul(2).saturating_add(64));
    to_vec_pretty_into(value, &mut out)?;
    Ok(out)
}

/// Serialize `value` as a compact JSON `String`.
#[inline]
pub fn to_string<T: JsonSerialize + ?Sized>(value: &T) -> Result<String, CodecError> {
    let bytes = to_vec(value)?;
    // SAFETY: `CodecWriter` only emits valid UTF-8 JSON bytes.
    Ok(unsafe { String::from_utf8_unchecked(bytes) })
}

/// Serialize `value` as a 2-space pretty-printed JSON `String`.
#[inline]
pub fn to_string_pretty<T: JsonSerialize + ?Sized>(value: &T) -> Result<String, CodecError> {
    let bytes = to_vec_pretty(value)?;
    // SAFETY: `CodecWriter` only emits valid UTF-8 JSON bytes.
    Ok(unsafe { String::from_utf8_unchecked(bytes) })
}

#[cfg(feature = "std")]
const STREAM_IO_BUF_CAP: usize = 64 * 1024;

/// Serialize `value` as compact JSON directly into any [`std::io::Write`] sink using a bounded
/// 64 KiB `O(1)` memory buffer inside a whole-pass SIMD region.
#[cfg(feature = "std")]
#[cfg_attr(docsrs, doc(cfg(feature = "std")))]
pub fn to_writer<W: std::io::Write, T: JsonSerialize + ?Sized>(
    mut writer: W,
    value: &T,
) -> Result<(), CodecError> {
    let mut buf = Vec::new();
    let mut sink = crate::serialize::RawSinkState::new(&mut writer);
    let mode = select_escape_mode();
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if mode == MODE_AVX512 {
        #[target_feature(enable = "avx512f,avx512bw,avx512vl,bmi1,bmi2,lzcnt,popcnt,avx2")]
        unsafe fn run_512<T: JsonSerialize + ?Sized>(
            buf: &mut Vec<u8>,
            sink: &mut crate::serialize::RawSinkState,
            val: &T,
        ) -> Result<(), CodecError> {
            let mut w = CodecWriter::<false>::with_sink(buf, sink, STREAM_IO_BUF_CAP, MODE_AVX512);
            val.json_serialize(&mut w)?;
            w.finish_writer()
        }
        return unsafe { run_512(&mut buf, &mut sink, value) };
    }
    #[cfg(all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ))]
    if mode == MODE_AVX2 {
        #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
        unsafe fn run_avx2<T: JsonSerialize + ?Sized>(
            buf: &mut Vec<u8>,
            sink: &mut crate::serialize::RawSinkState,
            val: &T,
        ) -> Result<(), CodecError> {
            let mut w = CodecWriter::<false>::with_sink(buf, sink, STREAM_IO_BUF_CAP, MODE_AVX2);
            val.json_serialize(&mut w)?;
            w.finish_writer()
        }
        return unsafe { run_avx2(&mut buf, &mut sink, value) };
    }
    let mut w = CodecWriter::<false>::with_sink(&mut buf, &mut sink, STREAM_IO_BUF_CAP, mode);
    value.json_serialize(&mut w)?;
    w.finish_writer()
}

/// Serialize `value` as 2-space pretty-printed JSON directly into any [`std::io::Write`] sink
/// using a bounded 64 KiB `O(1)` memory buffer.
#[cfg(feature = "std")]
#[cfg_attr(docsrs, doc(cfg(feature = "std")))]
pub fn to_writer_pretty<W: std::io::Write, T: JsonSerialize + ?Sized>(
    mut writer: W,
    value: &T,
) -> Result<(), CodecError> {
    let mut buf = Vec::new();
    let mut sink = crate::serialize::RawSinkState::new(&mut writer);
    let mode = select_escape_mode();
    let mut w = CodecWriter::<true>::with_sink(&mut buf, &mut sink, STREAM_IO_BUF_CAP, mode);
    value.json_serialize(&mut w)?;
    w.finish_writer()
}

/// Stream an arbitrary iterator of `items` as newline-delimited JSON (`\n` after each record)
/// into `writer` in 64 KiB `O(1)` memory chunks inside a single whole-pass SIMD region.
#[cfg(feature = "std")]
#[cfg_attr(docsrs, doc(cfg(feature = "std")))]
pub fn encode_ndjson_to_writer<W, I, T>(mut writer: W, items: I) -> Result<(), CodecError>
where
    W: std::io::Write,
    I: IntoIterator<Item = T>,
    T: JsonSerialize,
{
    let mut buf = Vec::new();
    let mut sink = crate::serialize::RawSinkState::new(&mut writer);
    let mode = select_escape_mode();
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if mode == MODE_AVX512 {
        #[target_feature(enable = "avx512f,avx512bw,avx512vl,bmi1,bmi2,lzcnt,popcnt,avx2")]
        unsafe fn run_512<I: IntoIterator<Item = T>, T: JsonSerialize>(
            buf: &mut Vec<u8>,
            sink: &mut crate::serialize::RawSinkState,
            items: I,
        ) -> Result<(), CodecError> {
            let mut w = CodecWriter::<false>::with_sink(buf, sink, STREAM_IO_BUF_CAP, MODE_AVX512);
            for item in items {
                item.json_serialize(&mut w)?;
                w.raw.write_byte(b'\n');
            }
            w.finish_writer()
        }
        return unsafe { run_512(&mut buf, &mut sink, items) };
    }
    #[cfg(all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ))]
    if mode == MODE_AVX2 {
        #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
        unsafe fn run_avx2<I: IntoIterator<Item = T>, T: JsonSerialize>(
            buf: &mut Vec<u8>,
            sink: &mut crate::serialize::RawSinkState,
            items: I,
        ) -> Result<(), CodecError> {
            let mut w = CodecWriter::<false>::with_sink(buf, sink, STREAM_IO_BUF_CAP, MODE_AVX2);
            for item in items {
                item.json_serialize(&mut w)?;
                w.raw.write_byte(b'\n');
            }
            w.finish_writer()
        }
        return unsafe { run_avx2(&mut buf, &mut sink, items) };
    }
    let mut w = CodecWriter::<false>::with_sink(&mut buf, &mut sink, STREAM_IO_BUF_CAP, mode);
    for item in items {
        item.json_serialize(&mut w)?;
        w.raw.write_byte(b'\n');
    }
    w.finish_writer()
}

/// Deserialize an owned `T` from any [`std::io::Read`] source with fused Stage-1 SIMD UTF-8 validation.
#[cfg(feature = "std")]
#[cfg_attr(docsrs, doc(cfg(feature = "std")))]
pub fn from_reader<R, T>(mut reader: R) -> Result<T, CodecError>
where
    R: std::io::Read,
    T: for<'de> JsonDeserialize<'de>,
{
    let mut bytes = Vec::new();
    reader
        .read_to_end(&mut bytes)
        .map_err(|e| CodecError::custom(format!("I/O read error: {e}")))?;
    from_slice(&bytes)
}

/// Stream typed NDJSON records from any [`std::io::Read`] source in bounded 64 KiB `O(1)` memory
/// windows with fused Stage-1 SIMD UTF-8 validation and global line-number tracking on error.
///
/// Returning `Ok(false)` from `on_item` stops reading early cleanly.
#[cfg(feature = "std")]
#[cfg_attr(docsrs, doc(cfg(feature = "std")))]
pub fn for_each_ndjson_reader<R, T, F>(mut reader: R, mut on_item: F) -> Result<(), CodecError>
where
    R: std::io::Read,
    T: for<'de> JsonDeserialize<'de>,
    F: FnMut(T) -> Result<bool, CodecError>,
{
    let mut buf = alloc::vec![0u8; STREAM_IO_BUF_CAP];
    let mut filled = 0usize;
    let mut prior_lines = 0usize;
    let mut prior_bytes = 0usize;
    let mut stopped = false;

    with_tls_scratch(|sc| {
        loop {
            if filled == buf.len() {
                buf.resize(buf.len().saturating_mul(2), 0);
            }
            let n = match reader.read(&mut buf[filled..]) {
                Ok(n) => n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(CodecError::custom(format!("I/O read error: {e}"))),
            };
            if n == 0 {
                if filled > 0 {
                    let window = &buf[..filled];
                    if let Err(mut err) = stream_ndjson_impl::<true, T, _>(window, sc, |item| {
                        let keep = on_item(item)?;
                        if !keep {
                            stopped = true;
                        }
                        Ok(keep)
                    }) {
                        err.line = if err.line > 0 {
                            err.line.saturating_add(prior_lines)
                        } else {
                            0
                        };
                        err.byte_offset = err.byte_offset.saturating_add(prior_bytes);
                        return Err(err);
                    }
                }
                break;
            }
            filled += n;
            let Some(last_nl) = buf[..filled].iter().rposition(|&b| b == b'\n') else {
                continue;
            };
            let end = last_nl + 1;
            let window = &buf[..end];
            if let Err(mut err) = stream_ndjson_impl::<true, T, _>(window, sc, |item| {
                let keep = on_item(item)?;
                if !keep {
                    stopped = true;
                }
                Ok(keep)
            }) {
                err.line = if err.line > 0 {
                    err.line.saturating_add(prior_lines)
                } else {
                    0
                };
                err.byte_offset = err.byte_offset.saturating_add(prior_bytes);
                return Err(err);
            }
            if stopped {
                break;
            }
            prior_lines =
                prior_lines.saturating_add(crate::index_parser::count_newlines_fast(window));
            prior_bytes = prior_bytes.saturating_add(end);
            buf.copy_within(end..filled, 0);
            filled -= end;
        }
        Ok(())
    })
}

fn stream_ndjson_impl<'de, const CHECK_UTF8: bool, T, F>(
    bytes: &'de [u8],
    scratch: &mut crate::index_parser::ParserScratch,
    mut on_item: F,
) -> Result<(), CodecError>
where
    T: JsonDeserialize<'de>,
    F: FnMut(T) -> Result<bool, CodecError>,
{
    const WIN: usize = 64 * 1024;
    let mut err_slot: Option<CodecError> = None;
    let mut str_scratch = Vec::new();
    let res = {
        #[cfg(target_arch = "x86_64")]
        if crate::detect::bmi2_popcnt() {
            #[target_feature(enable = "bmi1,bmi2,lzcnt,popcnt")]
            unsafe fn run_bmi<'de, const CHECK: bool, T, F>(
                bytes: &'de [u8],
                scratch: &mut crate::index_parser::ParserScratch,
                str_scratch: &mut Vec<u8>,
                err_slot: &mut Option<CodecError>,
                on_item: &mut F,
            ) -> Result<(), JsonParseError>
            where
                T: JsonDeserialize<'de>,
                F: FnMut(T) -> Result<bool, CodecError>,
            {
                run_token_ndjson::<CHECK, true, WIN, _>(bytes, scratch, |val| {
                    match T::json_deserialize(CodecReader::new(val, str_scratch)) {
                        Ok(item) => match on_item(item) {
                            Ok(keep) => Ok(keep),
                            Err(e) => {
                                *err_slot = Some(e);
                                Ok(false)
                            }
                        },
                        Err(e) => {
                            *err_slot = Some(e);
                            Ok(false)
                        }
                    }
                })
            }
            unsafe {
                run_bmi::<CHECK_UTF8, T, F>(
                    bytes,
                    scratch,
                    &mut str_scratch,
                    &mut err_slot,
                    &mut on_item,
                )
            }
        } else {
            run_token_ndjson::<CHECK_UTF8, false, WIN, _>(bytes, scratch, |val| {
                match T::json_deserialize(CodecReader::new(val, &mut str_scratch)) {
                    Ok(item) => match on_item(item) {
                        Ok(keep) => Ok(keep),
                        Err(e) => {
                            err_slot = Some(e);
                            Ok(false)
                        }
                    },
                    Err(e) => {
                        err_slot = Some(e);
                        Ok(false)
                    }
                }
            })
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            run_token_ndjson::<CHECK_UTF8, false, WIN, _>(bytes, scratch, |val| {
                match T::json_deserialize(CodecReader::new(val, &mut str_scratch)) {
                    Ok(item) => match on_item(item) {
                        Ok(keep) => Ok(keep),
                        Err(e) => {
                            err_slot = Some(e);
                            Ok(false)
                        }
                    },
                    Err(e) => {
                        err_slot = Some(e);
                        Ok(false)
                    }
                }
            })
        }
    };
    res.map_err(CodecError::from)?;
    if let Some(e) = err_slot {
        return Err(e);
    }
    Ok(())
}

/// Stream typed NDJSON records from raw UTF-8 `bytes` with fused Stage-1 SIMD UTF-8 validation.
///
/// Returning `Ok(false)` from `on_item` stops early cleanly. Supports zero-copy `&'de str` fields!
#[inline]
pub fn for_each_ndjson<'de, T, F>(bytes: &'de [u8], on_item: F) -> Result<(), CodecError>
where
    T: JsonDeserialize<'de>,
    F: FnMut(T) -> Result<bool, CodecError>,
{
    with_tls_scratch(|sc| stream_ndjson_impl::<true, T, F>(bytes, sc, on_item))
}

/// Stream typed NDJSON records from a validated `&'de str` slice.
#[inline]
pub fn for_each_ndjson_str<'de, T, F>(input: &'de str, on_item: F) -> Result<(), CodecError>
where
    T: JsonDeserialize<'de>,
    F: FnMut(T) -> Result<bool, CodecError>,
{
    with_tls_scratch(|sc| stream_ndjson_impl::<false, T, F>(input.as_bytes(), sc, on_item))
}

/// Decode all NDJSON records from `bytes` into a `Vec<T>` on a single thread (zero-copy `&'de str` capable).
pub fn decode_ndjson<'de, T: JsonDeserialize<'de>>(bytes: &'de [u8]) -> Result<Vec<T>, CodecError> {
    let mut out = Vec::with_capacity((bytes.len() / 64).max(16));
    for_each_ndjson(bytes, |item| {
        fast_push(&mut out, item);
        Ok(true)
    })?;
    Ok(out)
}

/// Decode all NDJSON records from `bytes` across all active [`WorkerPool`](crate::WorkerPool) cores,
/// preserving exact input order and supporting zero-copy `&'de str` fields!
pub fn decode_ndjson_par<'de, T>(bytes: &'de [u8]) -> Result<Vec<T>, CodecError>
where
    T: JsonDeserialize<'de> + Send,
{
    let Some(chunks) = crate::index_parser::par_ndjson_byte_chunks(bytes, 65_536) else {
        return decode_ndjson(bytes);
    };
    let results: Vec<Result<Vec<T>, CodecError>> = crate::pool::global_pool().par_map_indexed(
        chunks.len(),
        2,
        &|idx, sc: &mut crate::index_parser::ParserScratch| {
            let chunk = chunks[idx];
            let mut part = Vec::with_capacity((chunk.len() / 64).max(16));
            stream_ndjson_impl::<true, T, _>(chunk, sc, |item| {
                fast_push(&mut part, item);
                Ok(true)
            })?;
            Ok(part)
        },
    );
    let mut total = 0usize;
    for (idx, r) in results.iter().enumerate() {
        match r {
            Ok(v) => total += v.len(),
            Err(e) => {
                let mut err = e.clone();
                let chunk_off = (chunks[idx].as_ptr() as usize) - (bytes.as_ptr() as usize);
                if chunk_off > 0 {
                    err.shift_window(&bytes[..chunk_off], chunk_off);
                }
                return Err(err);
            }
        }
    }
    let mut out = Vec::with_capacity(total);
    for mut part in results.into_iter().flatten() {
        out.append(&mut part);
    }
    Ok(out)
}

/// Serialize a slice of `items` as newline-delimited JSON (`\n` after each record) into `out`
/// inside a single whole-pass SIMD region.
pub fn encode_ndjson_into<T: JsonSerialize>(
    items: &[T],
    out: &mut Vec<u8>,
) -> Result<(), CodecError> {
    if items.is_empty() {
        return Ok(());
    }
    let per_item = items[0].byte_hint().saturating_add(2);
    let hint = items.len().saturating_mul(per_item);
    let mode = select_escape_mode();
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if mode == MODE_AVX512 {
        #[target_feature(enable = "avx512f,avx512bw,avx512vl,bmi1,bmi2,lzcnt,popcnt,avx2")]
        unsafe fn run_512<T: JsonSerialize>(
            items: &[T],
            out: &mut Vec<u8>,
            hint: usize,
        ) -> Result<(), CodecError> {
            let mut w = CodecWriter::<false>::with_mode(out, hint, MODE_AVX512);
            for item in items {
                item.json_serialize(&mut w)?;
                w.raw.write_byte(b'\n');
            }
            w.finish();
            Ok(())
        }
        return unsafe { run_512(items, out, hint) };
    }
    #[cfg(all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ))]
    if mode == MODE_AVX2 {
        #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
        unsafe fn run_avx2<T: JsonSerialize>(
            items: &[T],
            out: &mut Vec<u8>,
            hint: usize,
        ) -> Result<(), CodecError> {
            let mut w = CodecWriter::<false>::with_mode(out, hint, MODE_AVX2);
            for item in items {
                item.json_serialize(&mut w)?;
                w.raw.write_byte(b'\n');
            }
            w.finish();
            Ok(())
        }
        return unsafe { run_avx2(items, out, hint) };
    }
    let mut w = CodecWriter::<false>::with_mode(out, hint, mode);
    for item in items {
        item.json_serialize(&mut w)?;
        w.raw.write_byte(b'\n');
    }
    w.finish();
    Ok(())
}

/// Serialize `items` into a newline-delimited JSON `Vec<u8>`.
#[inline]
pub fn encode_ndjson<T: JsonSerialize>(items: &[T]) -> Result<Vec<u8>, CodecError> {
    let mut out = Vec::new();
    encode_ndjson_into(items, &mut out)?;
    Ok(out)
}

/// Serialize `items` into newline-delimited JSON across all active [`WorkerPool`](crate::WorkerPool) cores.
pub fn encode_ndjson_par<T: JsonSerialize + Sync>(items: &[T]) -> Result<Vec<u8>, CodecError> {
    let threads = crate::pool::effective_threads();
    if threads <= 1 || items.len() < 1024 {
        return encode_ndjson(items);
    }
    let n_chunks = (threads * 2).min(items.len() / 256).max(2);
    let chunk_size = items.len().div_ceil(n_chunks);
    let slices: Vec<&[T]> = items.chunks(chunk_size).collect();
    let parts: Vec<Result<Vec<u8>, CodecError>> =
        crate::pool::global_pool().par_map_indexed(slices.len(), 2, &|idx, _: &mut ()| {
            let mut buf = Vec::new();
            encode_ndjson_into(slices[idx], &mut buf)?;
            Ok(buf)
        });
    let mut total = 0usize;
    for p in &parts {
        match p {
            Ok(b) => total += b.len(),
            Err(e) => return Err(e.clone()),
        }
    }
    let mut out = Vec::with_capacity(total);
    for b in parts.into_iter().flatten() {
        crate::bpath_prim::fast_extend_bytes(&mut out, &b);
    }
    Ok(out)
}

impl JsonSerialize for () {
    const MIN_JSON_BYTES: usize = 4;
    #[inline(always)]
    fn json_serialize<const PRETTY: bool>(
        &self,
        w: &mut CodecWriter<'_, PRETTY>,
    ) -> Result<(), CodecError> {
        w.write_null();
        Ok(())
    }
}

impl<'de> JsonDeserialize<'de> for () {
    #[inline(always)]
    fn json_deserialize(r: CodecReader<'_, 'de, '_, '_>) -> Result<Self, CodecError> {
        r.read_null()
    }
}

impl JsonSerialize for IgnoredAny {
    const MIN_JSON_BYTES: usize = 4;
    #[inline(always)]
    fn json_serialize<const PRETTY: bool>(
        &self,
        w: &mut CodecWriter<'_, PRETTY>,
    ) -> Result<(), CodecError> {
        w.write_null();
        Ok(())
    }
}

impl<'de> JsonDeserialize<'de> for IgnoredAny {
    #[inline(always)]
    fn json_deserialize(r: CodecReader<'_, 'de, '_, '_>) -> Result<Self, CodecError> {
        let _ = r.read_raw_json()?;
        Ok(IgnoredAny)
    }
}

impl JsonSerialize for RawJson<'_> {
    #[inline(always)]
    fn byte_hint(&self) -> usize {
        self.0.len()
    }
    #[inline(always)]
    fn json_serialize<const PRETTY: bool>(
        &self,
        w: &mut CodecWriter<'_, PRETTY>,
    ) -> Result<(), CodecError> {
        w.write_raw_json(self.0);
        Ok(())
    }
}

impl<'de> JsonDeserialize<'de> for RawJson<'de> {
    #[inline(always)]
    fn json_deserialize(r: CodecReader<'_, 'de, '_, '_>) -> Result<Self, CodecError> {
        r.read_raw_json().map(RawJson)
    }
}

impl JsonSerialize for RawValue {
    #[inline(always)]
    fn byte_hint(&self) -> usize {
        self.get().len()
    }
    #[inline(always)]
    fn json_serialize<const PRETTY: bool>(
        &self,
        w: &mut CodecWriter<'_, PRETTY>,
    ) -> Result<(), CodecError> {
        w.write_raw_json(self.get());
        Ok(())
    }
}

impl<'de> JsonDeserialize<'de> for RawValue {
    #[inline]
    fn json_deserialize(r: CodecReader<'_, 'de, '_, '_>) -> Result<Self, CodecError> {
        Ok(RawValue::new(r.read_raw_json()?))
    }
}

impl JsonSerialize for Number {
    #[inline(always)]
    fn json_serialize<const PRETTY: bool>(
        &self,
        w: &mut CodecWriter<'_, PRETTY>,
    ) -> Result<(), CodecError> {
        match *self {
            Number::I64(i) => {
                w.write_i64(i);
                Ok(())
            }
            Number::U64(u) => {
                w.write_u64(u);
                Ok(())
            }
            Number::F64(f) => w.write_f64(f),
        }
    }
}

impl<'de> JsonDeserialize<'de> for Number {
    #[inline]
    fn json_deserialize(r: CodecReader<'_, 'de, '_, '_>) -> Result<Self, CodecError> {
        let (val, _) = r.into_parts();
        let (doc, tp, te) = val.doc_and_tok();
        val.into_number()?
            .ok_or_else(|| CodecError::at_tok(doc, tp, te, "expected JSON number"))
    }
}

impl JsonSerialize for bool {
    const MIN_JSON_BYTES: usize = 4;
    #[inline(always)]
    fn json_serialize<const PRETTY: bool>(
        &self,
        w: &mut CodecWriter<'_, PRETTY>,
    ) -> Result<(), CodecError> {
        w.write_bool(*self);
        Ok(())
    }
}

impl<'de> JsonDeserialize<'de> for bool {
    #[inline(always)]
    fn json_deserialize(r: CodecReader<'_, 'de, '_, '_>) -> Result<Self, CodecError> {
        r.read_bool()
    }
}

#[inline(always)]
fn serialize_u64_slice_fast(items: &[u64], raw: &mut RawBuf<'_>) {
    raw.ensure(items.len().min(64) * 21 + 16);
    let (mut p, mut end) = (raw.ptr, raw.end);
    unsafe {
        *p = b'[';
        p = p.add(1);
        for (i, &v) in items.iter().enumerate() {
            if (end as usize).wrapping_sub(p as usize) < 32 {
                raw.ptr = p;
                raw.ensure((items.len() - i).min(64) * 21 + 16);
                (p, end) = (raw.ptr, raw.end);
            }
            if i > 0 {
                *p = b',';
                p = p.add(1);
            }
            p = write_u64_ptr(p, v);
        }
        *p = b']';
        raw.ptr = p.add(1);
    }
}

#[inline(always)]
fn serialize_i64_slice_fast(items: &[i64], raw: &mut RawBuf<'_>) {
    raw.ensure(items.len().min(64) * 21 + 16);
    let (mut p, mut end) = (raw.ptr, raw.end);
    unsafe {
        *p = b'[';
        p = p.add(1);
        for (i, &v) in items.iter().enumerate() {
            if (end as usize).wrapping_sub(p as usize) < 32 {
                raw.ptr = p;
                raw.ensure((items.len() - i).min(64) * 21 + 16);
                (p, end) = (raw.ptr, raw.end);
            }
            if i > 0 {
                *p = b',';
                p = p.add(1);
            }
            p = write_i64_ptr(p, v);
        }
        *p = b']';
        raw.ptr = p.add(1);
    }
}

impl JsonSerialize for u64 {
    #[inline(always)]
    fn json_serialize<const PRETTY: bool>(
        &self,
        w: &mut CodecWriter<'_, PRETTY>,
    ) -> Result<(), CodecError> {
        w.write_u64(*self);
        Ok(())
    }

    #[inline]
    fn json_serialize_slice<const PRETTY: bool>(
        items: &[Self],
        w: &mut CodecWriter<'_, PRETTY>,
    ) -> Result<(), CodecError> {
        if !PRETTY && !items.is_empty() {
            serialize_u64_slice_fast(items, &mut w.raw);
            return Ok(());
        }
        if items.is_empty() {
            w.raw.write_bytes_short(b"[]");
            return Ok(());
        }
        w.write_seq(items)
    }
}

impl<'de> JsonDeserialize<'de> for u64 {
    #[inline(always)]
    fn json_deserialize(r: CodecReader<'_, 'de, '_, '_>) -> Result<Self, CodecError> {
        r.read_u64()
    }

    #[inline]
    fn json_deserialize_vec(r: CodecReader<'_, 'de, '_, '_>) -> Result<Vec<Self>, CodecError> {
        let (val, _) = r.into_parts();
        let mut arr = val.array()?;
        let mut out = Vec::with_capacity(16);
        while let Some(v) = arr.next_u64()? {
            fast_push(&mut out, v);
        }
        Ok(out)
    }
}

impl JsonSerialize for i64 {
    #[inline(always)]
    fn json_serialize<const PRETTY: bool>(
        &self,
        w: &mut CodecWriter<'_, PRETTY>,
    ) -> Result<(), CodecError> {
        w.write_i64(*self);
        Ok(())
    }

    #[inline]
    fn json_serialize_slice<const PRETTY: bool>(
        items: &[Self],
        w: &mut CodecWriter<'_, PRETTY>,
    ) -> Result<(), CodecError> {
        if !PRETTY && !items.is_empty() {
            serialize_i64_slice_fast(items, &mut w.raw);
            return Ok(());
        }
        if items.is_empty() {
            w.raw.write_bytes_short(b"[]");
            return Ok(());
        }
        w.write_seq(items)
    }
}

impl<'de> JsonDeserialize<'de> for i64 {
    #[inline(always)]
    fn json_deserialize(r: CodecReader<'_, 'de, '_, '_>) -> Result<Self, CodecError> {
        r.read_i64()
    }

    #[inline]
    fn json_deserialize_vec(r: CodecReader<'_, 'de, '_, '_>) -> Result<Vec<Self>, CodecError> {
        let (val, _) = r.into_parts();
        let mut arr = val.array()?;
        let mut out = Vec::with_capacity(16);
        while let Some(v) = arr.next_i64()? {
            fast_push(&mut out, v);
        }
        Ok(out)
    }
}

macro_rules! impl_small_uint {
    ($($ty:ty),* $(,)?) => {
        $(
            impl JsonSerialize for $ty {
                #[inline(always)]
                fn json_serialize<const PRETTY: bool>(
                    &self,
                    w: &mut CodecWriter<'_, PRETTY>,
                ) -> Result<(), CodecError> {
                    w.write_u64(*self as u64);
                    Ok(())
                }
            }
            impl<'de> JsonDeserialize<'de> for $ty {
                #[inline(always)]
                fn json_deserialize(r: CodecReader<'_, 'de, '_, '_>) -> Result<Self, CodecError> {
                    let (doc, tp, te) = r.val.doc_and_tok();
                    let n = r.read_u64()?;
                    <$ty>::try_from(n).map_err(|_| {
                        CodecError::at_tok(doc, tp, te, "unsigned integer out of target range")
                    })
                }
            }
        )*
    };
}

macro_rules! impl_small_sint {
    ($($ty:ty),* $(,)?) => {
        $(
            impl JsonSerialize for $ty {
                #[inline(always)]
                fn json_serialize<const PRETTY: bool>(
                    &self,
                    w: &mut CodecWriter<'_, PRETTY>,
                ) -> Result<(), CodecError> {
                    w.write_i64(*self as i64);
                    Ok(())
                }
            }
            impl<'de> JsonDeserialize<'de> for $ty {
                #[inline(always)]
                fn json_deserialize(r: CodecReader<'_, 'de, '_, '_>) -> Result<Self, CodecError> {
                    let (doc, tp, te) = r.val.doc_and_tok();
                    let n = r.read_i64()?;
                    <$ty>::try_from(n).map_err(|_| {
                        CodecError::at_tok(doc, tp, te, "signed integer out of target range")
                    })
                }
            }
        )*
    };
}

impl_small_uint!(u8, u16, u32, usize);
impl_small_sint!(i8, i16, i32, isize);

impl JsonSerialize for u128 {
    #[inline]
    fn json_serialize<const PRETTY: bool>(
        &self,
        w: &mut CodecWriter<'_, PRETTY>,
    ) -> Result<(), CodecError> {
        w.write_u128(*self);
        Ok(())
    }
}

impl<'de> JsonDeserialize<'de> for u128 {
    #[inline]
    fn json_deserialize(r: CodecReader<'_, 'de, '_, '_>) -> Result<Self, CodecError> {
        r.read_u128()
    }
}

impl JsonSerialize for i128 {
    #[inline]
    fn json_serialize<const PRETTY: bool>(
        &self,
        w: &mut CodecWriter<'_, PRETTY>,
    ) -> Result<(), CodecError> {
        w.write_i128(*self);
        Ok(())
    }
}

impl<'de> JsonDeserialize<'de> for i128 {
    #[inline]
    fn json_deserialize(r: CodecReader<'_, 'de, '_, '_>) -> Result<Self, CodecError> {
        r.read_i128()
    }
}

impl JsonSerialize for f64 {
    const MIN_JSON_BYTES: usize = 3;

    #[inline(always)]
    fn __as_f64(&self) -> Option<f64> {
        Some(*self)
    }

    #[inline(always)]
    fn json_serialize<const PRETTY: bool>(
        &self,
        w: &mut CodecWriter<'_, PRETTY>,
    ) -> Result<(), CodecError> {
        w.write_f64(*self)
    }

    #[inline]
    fn json_serialize_slice<const PRETTY: bool>(
        items: &[Self],
        w: &mut CodecWriter<'_, PRETTY>,
    ) -> Result<(), CodecError> {
        if items.is_empty() {
            w.raw.write_bytes_short(b"[]");
            return Ok(());
        }
        if !PRETTY {
            w.raw
                .ensure(items.len().min(64) * 24 + 2 * F64_BUF_SLACK + 16);
            let (mut p, mut end) = (w.raw.ptr, w.raw.end);
            unsafe {
                *p = b'[';
                p = p.add(1);
                let mut i = 0usize;
                while i + 1 < items.len() {
                    let (a, b) = (items[i], items[i + 1]);
                    if !a.is_finite() || !b.is_finite() {
                        w.raw.ptr = p;
                        return Err(CodecError::non_finite_float());
                    }
                    if (end as usize).wrapping_sub(p as usize) < 2 * F64_BUF_SLACK + 8 {
                        w.raw.ptr = p;
                        w.raw
                            .ensure((items.len() - i).min(64) * 24 + 2 * F64_BUF_SLACK + 16);
                        (p, end) = (w.raw.ptr, w.raw.end);
                    }
                    if i > 0 {
                        *p = b',';
                        p = p.add(1);
                    }
                    p = write_f64_pair_ptr(p, a, b);
                    i += 2;
                }
                if i < items.len() {
                    let last = items[i];
                    if !last.is_finite() {
                        w.raw.ptr = p;
                        return Err(CodecError::non_finite_float());
                    }
                    if (end as usize).wrapping_sub(p as usize) < F64_BUF_SLACK + 8 {
                        w.raw.ptr = p;
                        w.raw.ensure(F64_BUF_SLACK + 16);
                        p = w.raw.ptr;
                    }
                    if i > 0 {
                        *p = b',';
                        p = p.add(1);
                    }
                    p = write_f64_raw(p, last);
                }
                *p = b']';
                w.raw.ptr = p.add(1);
            }
            return Ok(());
        }
        w.write_seq(items)
    }
}

impl<'de> JsonDeserialize<'de> for f64 {
    #[inline(always)]
    fn __from_f64(v: f64) -> Option<Self> {
        Some(v)
    }

    #[inline(always)]
    fn json_deserialize(r: CodecReader<'_, 'de, '_, '_>) -> Result<Self, CodecError> {
        r.read_f64()
    }

    #[inline]
    fn json_deserialize_vec(r: CodecReader<'_, 'de, '_, '_>) -> Result<Vec<Self>, CodecError> {
        let (val, _) = r.into_parts();
        let mut arr = val.array()?;
        let mut out = Vec::with_capacity(16);
        while let Some(v) = arr.next_f64()? {
            fast_push(&mut out, v);
        }
        Ok(out)
    }
}

impl JsonSerialize for f32 {
    const MIN_JSON_BYTES: usize = 3;

    #[inline(always)]
    fn __as_f64(&self) -> Option<f64> {
        Some(f64::from(*self))
    }

    #[inline(always)]
    fn json_serialize<const PRETTY: bool>(
        &self,
        w: &mut CodecWriter<'_, PRETTY>,
    ) -> Result<(), CodecError> {
        w.write_f64(f64::from(*self))
    }
}

impl<'de> JsonDeserialize<'de> for f32 {
    #[inline(always)]
    fn __from_f64(v: f64) -> Option<Self> {
        let f = v as f32;
        f.is_finite().then_some(f)
    }

    #[inline(always)]
    fn json_deserialize(r: CodecReader<'_, 'de, '_, '_>) -> Result<Self, CodecError> {
        let (doc, tp, te) = r.val.doc_and_tok();
        let v = r.read_f64()? as f32;
        if !v.is_finite() {
            return Err(CodecError::at_tok(
                doc,
                tp,
                te,
                "floating-point number out of f32 range",
            ));
        }
        Ok(v)
    }
}

impl JsonSerialize for char {
    const MIN_JSON_BYTES: usize = 3;
    #[inline(always)]
    fn json_serialize<const PRETTY: bool>(
        &self,
        w: &mut CodecWriter<'_, PRETTY>,
    ) -> Result<(), CodecError> {
        let mut buf = [0u8; 4];
        w.write_str(self.encode_utf8(&mut buf));
        Ok(())
    }
}

impl<'de> JsonDeserialize<'de> for char {
    #[inline]
    fn json_deserialize(r: CodecReader<'_, 'de, '_, '_>) -> Result<Self, CodecError> {
        let (val, scratch) = r.into_parts();
        let (doc, tp, te) = val.doc_and_tok();
        let s = match val.decode_str_ref(scratch)? {
            Some(DecodedStr::Borrowed(s) | DecodedStr::Unescaped(s)) => s,
            None => {
                return Err(CodecError::at_tok(
                    doc,
                    tp,
                    te,
                    "expected single-character JSON string",
                ));
            }
        };
        let mut chars = s.chars();
        let ch = chars.next().ok_or_else(|| {
            CodecError::at_tok(doc, tp, te, "expected single character, got empty string")
        })?;
        if chars.next().is_some() {
            return Err(CodecError::at_tok(
                doc,
                tp,
                te,
                "expected single character, got multi-character string",
            ));
        }
        Ok(ch)
    }
}

impl JsonSerialize for str {
    const MIN_JSON_BYTES: usize = 2;
    #[inline(always)]
    fn byte_hint(&self) -> usize {
        self.len().saturating_add(2)
    }
    #[inline(always)]
    fn json_serialize<const PRETTY: bool>(
        &self,
        w: &mut CodecWriter<'_, PRETTY>,
    ) -> Result<(), CodecError> {
        w.write_str(self);
        Ok(())
    }
}

impl<'de> JsonDeserialize<'de> for &'de str {
    #[inline(always)]
    fn json_deserialize(r: CodecReader<'_, 'de, '_, '_>) -> Result<Self, CodecError> {
        r.read_borrowed_str()
    }
}

impl JsonSerialize for String {
    const MIN_JSON_BYTES: usize = 2;
    #[inline(always)]
    fn byte_hint(&self) -> usize {
        self.len().saturating_add(2)
    }
    #[inline(always)]
    fn json_serialize<const PRETTY: bool>(
        &self,
        w: &mut CodecWriter<'_, PRETTY>,
    ) -> Result<(), CodecError> {
        w.write_str(self.as_str());
        Ok(())
    }
}

impl<'de> JsonDeserialize<'de> for String {
    #[inline(always)]
    fn json_deserialize(r: CodecReader<'_, 'de, '_, '_>) -> Result<Self, CodecError> {
        r.read_string()
    }
}

impl JsonSerialize for Cow<'_, str> {
    const MIN_JSON_BYTES: usize = 2;
    #[inline(always)]
    fn byte_hint(&self) -> usize {
        self.len().saturating_add(2)
    }
    #[inline(always)]
    fn json_serialize<const PRETTY: bool>(
        &self,
        w: &mut CodecWriter<'_, PRETTY>,
    ) -> Result<(), CodecError> {
        w.write_str(self.as_ref());
        Ok(())
    }
}

impl<'de> JsonDeserialize<'de> for Cow<'de, str> {
    #[inline(always)]
    fn json_deserialize(r: CodecReader<'_, 'de, '_, '_>) -> Result<Self, CodecError> {
        r.read_cow_str()
    }
}

impl<T: JsonSerialize + ?Sized> JsonSerialize for &T {
    const MIN_JSON_BYTES: usize = T::MIN_JSON_BYTES;
    #[inline(always)]
    fn byte_hint(&self) -> usize {
        (**self).byte_hint()
    }
    #[inline(always)]
    fn __as_f64(&self) -> Option<f64> {
        (**self).__as_f64()
    }
    #[inline(always)]
    fn json_serialize<const PRETTY: bool>(
        &self,
        w: &mut CodecWriter<'_, PRETTY>,
    ) -> Result<(), CodecError> {
        (**self).json_serialize(w)
    }
}

impl<T: JsonSerialize + ?Sized> JsonSerialize for &mut T {
    const MIN_JSON_BYTES: usize = T::MIN_JSON_BYTES;
    #[inline(always)]
    fn byte_hint(&self) -> usize {
        (**self).byte_hint()
    }
    #[inline(always)]
    fn __as_f64(&self) -> Option<f64> {
        (**self).__as_f64()
    }
    #[inline(always)]
    fn json_serialize<const PRETTY: bool>(
        &self,
        w: &mut CodecWriter<'_, PRETTY>,
    ) -> Result<(), CodecError> {
        (**self).json_serialize(w)
    }
}

impl<T: JsonSerialize + ?Sized> JsonSerialize for Box<T> {
    const MIN_JSON_BYTES: usize = T::MIN_JSON_BYTES;
    #[inline(always)]
    fn byte_hint(&self) -> usize {
        (**self).byte_hint()
    }
    #[inline(always)]
    fn json_serialize<const PRETTY: bool>(
        &self,
        w: &mut CodecWriter<'_, PRETTY>,
    ) -> Result<(), CodecError> {
        (**self).json_serialize(w)
    }
}

impl<'de, T: JsonDeserialize<'de>> JsonDeserialize<'de> for Box<T> {
    #[inline]
    fn json_deserialize(r: CodecReader<'_, 'de, '_, '_>) -> Result<Self, CodecError> {
        T::json_deserialize(r).map(Box::new)
    }
}

impl<T: JsonSerialize + ?Sized> JsonSerialize for Rc<T> {
    const MIN_JSON_BYTES: usize = T::MIN_JSON_BYTES;
    #[inline(always)]
    fn byte_hint(&self) -> usize {
        (**self).byte_hint()
    }
    #[inline(always)]
    fn json_serialize<const PRETTY: bool>(
        &self,
        w: &mut CodecWriter<'_, PRETTY>,
    ) -> Result<(), CodecError> {
        (**self).json_serialize(w)
    }
}

impl<'de, T: JsonDeserialize<'de>> JsonDeserialize<'de> for Rc<T> {
    #[inline]
    fn json_deserialize(r: CodecReader<'_, 'de, '_, '_>) -> Result<Self, CodecError> {
        T::json_deserialize(r).map(Rc::new)
    }
}

impl<T: JsonSerialize + ?Sized> JsonSerialize for Arc<T> {
    const MIN_JSON_BYTES: usize = T::MIN_JSON_BYTES;
    #[inline(always)]
    fn byte_hint(&self) -> usize {
        (**self).byte_hint()
    }
    #[inline(always)]
    fn json_serialize<const PRETTY: bool>(
        &self,
        w: &mut CodecWriter<'_, PRETTY>,
    ) -> Result<(), CodecError> {
        (**self).json_serialize(w)
    }
}

impl<'de, T: JsonDeserialize<'de>> JsonDeserialize<'de> for Arc<T> {
    #[inline]
    fn json_deserialize(r: CodecReader<'_, 'de, '_, '_>) -> Result<Self, CodecError> {
        T::json_deserialize(r).map(Arc::new)
    }
}

macro_rules! impl_smart_str_and_slice {
    ($($ptr:ident),* $(,)?) => {
        $(
            impl<'de> JsonDeserialize<'de> for $ptr<str> {
                #[inline]
                fn json_deserialize(r: CodecReader<'_, 'de, '_, '_>) -> Result<Self, CodecError> {
                    let (val, scratch) = r.into_parts();
                    let (doc, tp, te) = val.doc_and_tok();
                    match val.decode_str_ref(scratch)? {
                        Some(DecodedStr::Borrowed(s) | DecodedStr::Unescaped(s)) => Ok($ptr::from(s)),
                        None => Err(CodecError::at_tok(doc, tp, te, "expected JSON string")),
                    }
                }
            }

            impl JsonMapKeyEncode for $ptr<str> {
                #[inline(always)]
                fn encode_map_key<const PRETTY: bool>(
                    &self,
                    w: &mut CodecWriter<'_, PRETTY>,
                ) -> Result<(), CodecError> {
                    w.write_dynamic_key(self);
                    Ok(())
                }
            }

            impl<'de> JsonMapKey<'de> for $ptr<str> {
                #[inline]
                fn decode_map_key(decoded: MapKeyStr<'de, '_>) -> Result<Self, CodecError> {
                    Ok($ptr::from(decoded.as_str()))
                }
            }

            impl<'de, T: JsonDeserialize<'de>> JsonDeserialize<'de> for $ptr<[T]> {
                #[inline]
                fn json_deserialize(r: CodecReader<'_, 'de, '_, '_>) -> Result<Self, CodecError> {
                    Vec::<T>::json_deserialize(r).map($ptr::from)
                }
            }
        )*
    };
}

impl_smart_str_and_slice!(Box, Rc, Arc);

macro_rules! impl_nonzero_int {
    (
        uint: $($nz_u:ty => $prim_u:ty),* ;
        sint: $($nz_i:ty => $prim_i:ty),*
    ) => {
        $(
            impl JsonSerialize for $nz_u {
                #[inline(always)]
                fn json_serialize<const PRETTY: bool>(
                    &self,
                    w: &mut CodecWriter<'_, PRETTY>,
                ) -> Result<(), CodecError> {
                    self.get().json_serialize(w)
                }
            }
            impl<'de> JsonDeserialize<'de> for $nz_u {
                #[inline]
                fn json_deserialize(r: CodecReader<'_, 'de, '_, '_>) -> Result<Self, CodecError> {
                    let (doc, tp, te) = r.val.doc_and_tok();
                    let n = <$prim_u>::json_deserialize(r)?;
                    <$nz_u>::new(n).ok_or_else(|| {
                        CodecError::at_tok(doc, tp, te, "expected non-zero unsigned integer")
                    })
                }
            }
            impl JsonMapKeyEncode for $nz_u {
                #[inline(always)]
                fn encode_map_key<const PRETTY: bool>(
                    &self,
                    w: &mut CodecWriter<'_, PRETTY>,
                ) -> Result<(), CodecError> {
                    self.get().encode_map_key(w)
                }
            }
            impl<'de> JsonMapKey<'de> for $nz_u {
                #[inline]
                fn decode_map_key(decoded: MapKeyStr<'de, '_>) -> Result<Self, CodecError> {
                    let n = <$prim_u>::decode_map_key(decoded)?;
                    <$nz_u>::new(n)
                        .ok_or_else(|| CodecError::msg_static("zero is not valid for NonZero map key"))
                }
            }
        )*
        $(
            impl JsonSerialize for $nz_i {
                #[inline(always)]
                fn json_serialize<const PRETTY: bool>(
                    &self,
                    w: &mut CodecWriter<'_, PRETTY>,
                ) -> Result<(), CodecError> {
                    self.get().json_serialize(w)
                }
            }
            impl<'de> JsonDeserialize<'de> for $nz_i {
                #[inline]
                fn json_deserialize(r: CodecReader<'_, 'de, '_, '_>) -> Result<Self, CodecError> {
                    let (doc, tp, te) = r.val.doc_and_tok();
                    let n = <$prim_i>::json_deserialize(r)?;
                    <$nz_i>::new(n).ok_or_else(|| {
                        CodecError::at_tok(doc, tp, te, "expected non-zero signed integer")
                    })
                }
            }
            impl JsonMapKeyEncode for $nz_i {
                #[inline(always)]
                fn encode_map_key<const PRETTY: bool>(
                    &self,
                    w: &mut CodecWriter<'_, PRETTY>,
                ) -> Result<(), CodecError> {
                    self.get().encode_map_key(w)
                }
            }
            impl<'de> JsonMapKey<'de> for $nz_i {
                #[inline]
                fn decode_map_key(decoded: MapKeyStr<'de, '_>) -> Result<Self, CodecError> {
                    let n = <$prim_i>::decode_map_key(decoded)?;
                    <$nz_i>::new(n)
                        .ok_or_else(|| CodecError::msg_static("zero is not valid for NonZero map key"))
                }
            }
        )*
    };
}

impl_nonzero_int!(
    uint:
        core::num::NonZeroU8 => u8,
        core::num::NonZeroU16 => u16,
        core::num::NonZeroU32 => u32,
        core::num::NonZeroU64 => u64,
        core::num::NonZeroU128 => u128,
        core::num::NonZeroUsize => usize ;
    sint:
        core::num::NonZeroI8 => i8,
        core::num::NonZeroI16 => i16,
        core::num::NonZeroI32 => i32,
        core::num::NonZeroI64 => i64,
        core::num::NonZeroI128 => i128,
        core::num::NonZeroIsize => isize
);

impl JsonSerialize for core::time::Duration {
    const MIN_JSON_BYTES: usize = 20;
    #[inline]
    fn json_serialize<const PRETTY: bool>(
        &self,
        w: &mut CodecWriter<'_, PRETTY>,
    ) -> Result<(), CodecError> {
        w.__struct_field_first(b"{\"secs\":", b"\"secs\": ");
        w.write_u64(self.as_secs());
        w.__struct_field_next(b",\"nanos\":", b"\"nanos\": ");
        w.write_u64(u64::from(self.subsec_nanos()));
        w.__struct_end();
        Ok(())
    }
}

impl<'de> JsonDeserialize<'de> for core::time::Duration {
    #[inline]
    fn json_deserialize(r: CodecReader<'_, 'de, '_, '_>) -> Result<Self, CodecError> {
        let (doc, start_tp, te) = r.val.doc_and_tok();
        let (mut obj, scratch) = r.__begin_object()?;
        let mut secs: Option<u64> = None;
        let mut nanos: Option<u32> = None;
        'fast: {
            secs = match obj.__try_first(b"\"secs\":") {
                Some(v) => Some(
                    v.__with_scratch(&mut *scratch)
                        .read_u64()
                        .map_err(|e| e.with_field("secs"))?,
                ),
                None => break 'fast,
            };
            nanos = match obj.__try_next(b"\"nanos\":") {
                Some(v) => Some(
                    u32::json_deserialize(v.__with_scratch(&mut *scratch))
                        .map_err(|e| e.with_field("nanos"))?,
                ),
                None => break 'fast,
            };
            if obj.__try_close() {
                let ns = nanos.unwrap();
                if ns >= 1_000_000_000 {
                    return Err(CodecError::at_tok(
                        doc,
                        start_tp,
                        te,
                        "Duration nanos must be < 1_000_000_000",
                    )
                    .with_field("nanos"));
                }
                return Ok(core::time::Duration::new(secs.unwrap(), ns));
            }
        }
        let mut kb = Vec::new();
        while let Some((k, v)) = obj.__next_field(&mut kb)? {
            match k {
                "secs" => {
                    secs = Some(
                        v.__with_scratch(&mut *scratch)
                            .read_u64()
                            .map_err(|e| e.with_field("secs"))?,
                    )
                }
                "nanos" => {
                    nanos = Some(
                        u32::json_deserialize(v.__with_scratch(&mut *scratch))
                            .map_err(|e| e.with_field("nanos"))?,
                    )
                }
                _ => v.skip(),
            }
        }
        let s = secs.ok_or_else(|| CodecError::missing_field("secs"))?;
        let ns = nanos.ok_or_else(|| CodecError::missing_field("nanos"))?;
        if ns >= 1_000_000_000 {
            return Err(CodecError::at_tok(
                doc,
                start_tp,
                te,
                "Duration nanos must be < 1_000_000_000",
            )
            .with_field("nanos"));
        }
        Ok(core::time::Duration::new(s, ns))
    }
}

fn write_tape_val_to_codec<const PRETTY: bool>(
    val: crate::tape::TapeValue<'_, '_>,
    w: &mut CodecWriter<'_, PRETTY>,
) -> Result<(), CodecError> {
    use crate::tape::TapeNode;
    match val.node() {
        TapeNode::Null => w.write_null(),
        TapeNode::Bool(b) => w.write_bool(b),
        TapeNode::I64(i) => w.write_i64(i),
        TapeNode::U64(u) => w.write_u64(u),
        TapeNode::F64(f) => w.write_f64(f)?,
        TapeNode::StrBorrowed { .. } | TapeNode::StrOwned { .. } => {
            w.write_str(val.as_str().unwrap_or(""));
        }
        TapeNode::Array { .. } => {
            let mut it = val.array_iter();
            let Some(first) = it.next() else {
                w.raw.write_bytes_short(b"[]");
                return Ok(());
            };
            w.__tuple_open();
            write_tape_val_to_codec(first, w)?;
            for elem in it {
                w.__tuple_sep();
                write_tape_val_to_codec(elem, w)?;
            }
            w.__tuple_close();
        }
        TapeNode::Object { .. } => {
            let mut it = val.object_iter();
            let Some((k0, v0)) = it.next() else {
                w.__struct_empty();
                return Ok(());
            };
            w.raw.write_byte(b'{');
            if PRETTY {
                w.depth += 1;
                write_comma_nl_indent(&mut w.raw, false, w.depth);
            }
            w.write_dynamic_key(k0);
            if PRETTY {
                w.raw.write_byte(b' ');
            }
            write_tape_val_to_codec(v0, w)?;
            for (k, v) in it {
                if PRETTY {
                    write_comma_nl_indent(&mut w.raw, true, w.depth);
                } else {
                    w.raw.write_byte(b',');
                }
                w.write_dynamic_key(k);
                if PRETTY {
                    w.raw.write_byte(b' ');
                }
                write_tape_val_to_codec(v, w)?;
            }
            w.__struct_end();
        }
    }
    Ok(())
}

impl JsonSerialize for crate::tape::TapeValue<'_, '_> {
    #[inline]
    fn json_serialize<const PRETTY: bool>(
        &self,
        w: &mut CodecWriter<'_, PRETTY>,
    ) -> Result<(), CodecError> {
        write_tape_val_to_codec(*self, w)
    }
}

impl JsonSerialize for crate::tape::Tape<'_> {
    #[inline]
    fn json_serialize<const PRETTY: bool>(
        &self,
        w: &mut CodecWriter<'_, PRETTY>,
    ) -> Result<(), CodecError> {
        write_tape_val_to_codec(self.root(), w)
    }
}

impl<'de> JsonDeserialize<'de> for crate::tape::Tape<'de> {
    #[inline]
    fn json_deserialize(r: CodecReader<'_, 'de, '_, '_>) -> Result<Self, CodecError> {
        let raw = r.read_raw_json()?;
        crate::tape::parse_tape(raw).map_err(CodecError::from)
    }
}

fn write_flat_val_to_codec<const PRETTY: bool>(
    val: crate::tape::FlatValue,
    arena: &crate::tape::FlatArena,
    w: &mut CodecWriter<'_, PRETTY>,
) -> Result<(), CodecError> {
    use crate::tape::FlatValue;
    match val {
        FlatValue::Null => w.write_null(),
        FlatValue::Bool(b) => w.write_bool(b),
        FlatValue::I64(i) => w.write_i64(i),
        FlatValue::U64(u) => w.write_u64(u),
        FlatValue::F64(f) => w.write_f64(f)?,
        FlatValue::String(idx) => w.write_str(arena.get_string(idx)),
        FlatValue::Array(idx) => {
            let items = arena.get_array(idx);
            let Some((&first, rest)) = items.split_first() else {
                w.raw.write_bytes_short(b"[]");
                return Ok(());
            };
            w.__tuple_open();
            write_flat_val_to_codec(first, arena, w)?;
            for &elem in rest {
                w.__tuple_sep();
                write_flat_val_to_codec(elem, arena, w)?;
            }
            w.__tuple_close();
        }
        FlatValue::Object(idx) => {
            let mut it = arena.object_iter(idx);
            let Some((k0, v0)) = it.next() else {
                w.__struct_empty();
                return Ok(());
            };
            w.raw.write_byte(b'{');
            if PRETTY {
                w.depth += 1;
                write_comma_nl_indent(&mut w.raw, false, w.depth);
            }
            w.write_dynamic_key(k0);
            if PRETTY {
                w.raw.write_byte(b' ');
            }
            write_flat_val_to_codec(v0, arena, w)?;
            for (k, v) in it {
                if PRETTY {
                    write_comma_nl_indent(&mut w.raw, true, w.depth);
                } else {
                    w.raw.write_byte(b',');
                }
                w.write_dynamic_key(k);
                if PRETTY {
                    w.raw.write_byte(b' ');
                }
                write_flat_val_to_codec(v, arena, w)?;
            }
            w.__struct_end();
        }
    }
    Ok(())
}

impl JsonSerialize for crate::tape::FlatArena {
    #[inline]
    fn json_serialize<const PRETTY: bool>(
        &self,
        w: &mut CodecWriter<'_, PRETTY>,
    ) -> Result<(), CodecError> {
        write_flat_val_to_codec(self.root(), self, w)
    }
}

impl<'de> JsonDeserialize<'de> for crate::tape::FlatArena {
    #[inline]
    fn json_deserialize(r: CodecReader<'_, 'de, '_, '_>) -> Result<Self, CodecError> {
        let raw = r.read_raw_json()?;
        crate::tape::parse_flat(raw).map_err(CodecError::from)
    }
}

#[cfg(feature = "dom")]
fn write_arena_val_to_codec<const PRETTY: bool>(
    val: crate::value::Value,
    arena: &crate::value::Arena,
    w: &mut CodecWriter<'_, PRETTY>,
) -> Result<(), CodecError> {
    use crate::value::Value;
    match val {
        Value::Null => w.write_null(),
        Value::Bool(b) => w.write_bool(b),
        Value::I64(i) => w.write_i64(i),
        Value::U64(u) => w.write_u64(u),
        Value::F64(f) => w.write_f64(f)?,
        Value::String(idx) => w.write_str(arena.get_string(idx)),
        Value::Array(idx) => {
            let items = arena.get_array(idx);
            let Some((&first, rest)) = items.split_first() else {
                w.raw.write_bytes_short(b"[]");
                return Ok(());
            };
            w.__tuple_open();
            write_arena_val_to_codec(first, arena, w)?;
            for &elem in rest {
                w.__tuple_sep();
                write_arena_val_to_codec(elem, arena, w)?;
            }
            w.__tuple_close();
        }
        Value::Object(idx) => {
            let (ks, vs) = arena.object_entries(idx);
            if ks.is_empty() {
                w.__struct_empty();
                return Ok(());
            }
            w.raw.write_byte(b'{');
            if PRETTY {
                w.depth += 1;
                write_comma_nl_indent(&mut w.raw, false, w.depth);
            }
            w.write_dynamic_key(arena.get_string(ks[0] as usize));
            if PRETTY {
                w.raw.write_byte(b' ');
            }
            write_arena_val_to_codec(vs[0], arena, w)?;
            for i in 1..ks.len() {
                if PRETTY {
                    write_comma_nl_indent(&mut w.raw, true, w.depth);
                } else {
                    w.raw.write_byte(b',');
                }
                w.write_dynamic_key(arena.get_string(ks[i] as usize));
                if PRETTY {
                    w.raw.write_byte(b' ');
                }
                write_arena_val_to_codec(vs[i], arena, w)?;
            }
            w.__struct_end();
        }
    }
    Ok(())
}

#[cfg(feature = "dom")]
#[cfg_attr(docsrs, doc(cfg(feature = "dom")))]
impl JsonSerialize for crate::value::Arena {
    #[inline]
    fn json_serialize<const PRETTY: bool>(
        &self,
        w: &mut CodecWriter<'_, PRETTY>,
    ) -> Result<(), CodecError> {
        write_arena_val_to_codec(self.root(), self, w)
    }
}

#[cfg(feature = "dom")]
#[cfg_attr(docsrs, doc(cfg(feature = "dom")))]
impl<'de> JsonDeserialize<'de> for crate::value::Arena {
    #[inline]
    fn json_deserialize(r: CodecReader<'_, 'de, '_, '_>) -> Result<Self, CodecError> {
        let raw = r.read_raw_json()?;
        crate::parser::parse(raw).map_err(CodecError::from)
    }
}

impl<T: JsonSerialize> JsonSerialize for Option<T> {
    const MIN_JSON_BYTES: usize = 4;
    #[inline(always)]
    fn byte_hint(&self) -> usize {
        match self {
            Some(v) => v.byte_hint(),
            None => 4,
        }
    }
    #[inline(always)]
    fn json_serialize<const PRETTY: bool>(
        &self,
        w: &mut CodecWriter<'_, PRETTY>,
    ) -> Result<(), CodecError> {
        match self {
            Some(v) => v.json_serialize(w),
            None => {
                w.write_null();
                Ok(())
            }
        }
    }
}

impl<'de, T: JsonDeserialize<'de>> JsonDeserialize<'de> for Option<T> {
    #[inline(always)]
    fn json_deserialize(r: CodecReader<'_, 'de, '_, '_>) -> Result<Self, CodecError> {
        if r.peek_byte()? == b'n' {
            r.read_null()?;
            Ok(None)
        } else {
            T::json_deserialize(r).map(Some)
        }
    }

    #[inline(always)]
    fn json_missing(_field: &'static str) -> Result<Self, CodecError> {
        Ok(None)
    }
}

impl<T: JsonSerialize> JsonSerialize for [T] {
    const MIN_JSON_BYTES: usize = 2;
    #[inline(always)]
    fn byte_hint(&self) -> usize {
        2 + self.len().saturating_mul(T::MIN_JSON_BYTES + 1)
    }
    #[inline(always)]
    fn json_serialize<const PRETTY: bool>(
        &self,
        w: &mut CodecWriter<'_, PRETTY>,
    ) -> Result<(), CodecError> {
        T::json_serialize_slice(self, w)
    }
}

impl<T: JsonSerialize> JsonSerialize for Vec<T> {
    const MIN_JSON_BYTES: usize = 2;
    #[inline(always)]
    fn byte_hint(&self) -> usize {
        self.as_slice().byte_hint()
    }
    #[inline(always)]
    fn json_serialize<const PRETTY: bool>(
        &self,
        w: &mut CodecWriter<'_, PRETTY>,
    ) -> Result<(), CodecError> {
        T::json_serialize_slice(self.as_slice(), w)
    }
}

impl<'de, T: JsonDeserialize<'de>> JsonDeserialize<'de> for Vec<T> {
    #[inline]
    fn json_deserialize(r: CodecReader<'_, 'de, '_, '_>) -> Result<Self, CodecError> {
        T::json_deserialize_vec(r)
    }
}

struct PartialArrayDrop<'a, T, const N: usize> {
    slots: &'a mut [MaybeUninit<T>; N],
    init: usize,
}

impl<T, const N: usize> Drop for PartialArrayDrop<'_, T, N> {
    fn drop(&mut self) {
        for i in 0..self.init {
            // SAFETY: elements `0..self.init` were initialized prior to an early error/panic.
            unsafe { self.slots[i].assume_init_drop() };
        }
    }
}

impl<T: JsonSerialize, const N: usize> JsonSerialize for [T; N] {
    const MIN_JSON_BYTES: usize = if N == 0 {
        2
    } else {
        2 + N * T::MIN_JSON_BYTES + (N - 1)
    };

    #[inline(always)]
    fn byte_hint(&self) -> usize {
        self.as_slice().byte_hint()
    }

    #[inline(always)]
    fn json_serialize<const PRETTY: bool>(
        &self,
        w: &mut CodecWriter<'_, PRETTY>,
    ) -> Result<(), CodecError> {
        if !PRETTY
            && N == 2
            && let (Some(a), Some(b)) = (self[0].__as_f64(), self[1].__as_f64())
        {
            if !a.is_finite() || !b.is_finite() {
                return Err(CodecError::non_finite_float());
            }
            w.raw.ensure(2 * F64_BUF_SLACK + 8);
            unsafe {
                let mut p = w.raw.ptr;
                *p = b'[';
                p = write_f64_pair_ptr(p.add(1), a, b);
                *p = b']';
                w.raw.ptr = p.add(1);
            }
            return Ok(());
        }
        T::json_serialize_slice(self.as_slice(), w)
    }

    #[inline]
    fn json_serialize_slice<const PRETTY: bool>(
        items: &[Self],
        w: &mut CodecWriter<'_, PRETTY>,
    ) -> Result<(), CodecError> {
        if !PRETTY && N == 2 && !items.is_empty() && items[0][0].__as_f64().is_some() {
            w.raw
                .ensure(items.len().min(32) * 52 + 2 * F64_BUF_SLACK + 16);
            let (mut p, mut end) = (w.raw.ptr, w.raw.end);
            unsafe {
                *p = b'[';
                p = p.add(1);
                for (i, pair) in items.iter().enumerate() {
                    let a = pair[0].__as_f64().unwrap_or(0.0);
                    let b = pair[1].__as_f64().unwrap_or(0.0);
                    if !a.is_finite() || !b.is_finite() {
                        w.raw.ptr = p;
                        return Err(CodecError::non_finite_float());
                    }
                    if (end as usize).wrapping_sub(p as usize) < 2 * F64_BUF_SLACK + 12 {
                        w.raw.ptr = p;
                        w.raw
                            .ensure((items.len() - i).min(32) * 52 + 2 * F64_BUF_SLACK + 16);
                        (p, end) = (w.raw.ptr, w.raw.end);
                    }
                    if i > 0 {
                        *p = b',';
                        p = p.add(1);
                    }
                    *p = b'[';
                    p = write_f64_pair_ptr(p.add(1), a, b);
                    *p = b']';
                    p = p.add(1);
                }
                *p = b']';
                w.raw.ptr = p.add(1);
            }
            return Ok(());
        }
        if items.is_empty() {
            w.raw.write_bytes_short(b"[]");
            return Ok(());
        }
        if !PRETTY {
            w.reserve(2 + items.len().saturating_mul(Self::MIN_JSON_BYTES + 1));
            w.raw.write_byte(b'[');
            items[0].json_serialize(w)?;
            for item in &items[1..] {
                w.raw.write_byte(b',');
                item.json_serialize(w)?;
            }
            w.raw.write_byte(b']');
            return Ok(());
        }
        w.write_seq(items)
    }
}

impl<'de, T: JsonDeserialize<'de>, const N: usize> JsonDeserialize<'de> for [T; N] {
    #[inline]
    fn json_deserialize(r: CodecReader<'_, 'de, '_, '_>) -> Result<Self, CodecError> {
        let (val, scratch) = r.into_parts();
        let mut arr = val.array()?;
        let mut slots: [MaybeUninit<T>; N] = [const { MaybeUninit::uninit() }; N];
        let mut guard = PartialArrayDrop {
            slots: &mut slots,
            init: 0,
        };
        while guard.init < N {
            let (doc, tp, te) = arr.doc_and_tok();
            let idx = guard.init;
            let elem = arr.next_value()?.ok_or_else(|| {
                CodecError::at_tok(
                    doc,
                    tp,
                    te,
                    "fewer elements in JSON array than fixed array length",
                )
            })?;
            let item = T::json_deserialize(CodecReader::new(elem, scratch))
                .map_err(|e| e.with_index(idx))?;
            guard.slots[idx].write(item);
            guard.init = idx + 1;
        }
        let (doc, tp, te) = arr.doc_and_tok();
        if arr.next_value()?.is_some() {
            return Err(CodecError::at_tok(
                doc,
                tp,
                te,
                "trailing elements in fixed-length JSON array",
            ));
        }
        core::mem::forget(guard);
        // SAFETY: all `N` elements of `slots` were initialized above, and `guard` was forgotten.
        Ok(unsafe { (&slots as *const [MaybeUninit<T>; N] as *const [T; N]).read() })
    }

    #[inline]
    fn json_deserialize_vec(r: CodecReader<'_, 'de, '_, '_>) -> Result<Vec<Self>, CodecError> {
        if N == 2 && T::__from_f64(0.0).is_some() {
            let (val, _) = r.into_parts();
            let (doc, tp, te) = val.doc_and_tok();
            let mut arr = val.array()?;
            let mut out: Vec<Self> = Vec::with_capacity(16);
            let mut overflow_idx: Option<usize> = None;
            let mut idx = 0usize;
            arr.for_each_f64_pair(|x, y| {
                if let (Some(a), Some(b)) = (T::__from_f64(x), T::__from_f64(y)) {
                    let mut pair: [MaybeUninit<T>; N] = [const { MaybeUninit::uninit() }; N];
                    pair[0].write(a);
                    pair[1].write(b);
                    // SAFETY: `N == 2` and both indices `0` and `1` were just initialized.
                    let elem =
                        unsafe { (&pair as *const [MaybeUninit<T>; N] as *const [T; N]).read() };
                    fast_push(&mut out, elem);
                } else if overflow_idx.is_none() {
                    overflow_idx = Some(idx);
                }
                idx += 1;
            })?;
            if let Some(bad_i) = overflow_idx {
                return Err(CodecError::at_tok(
                    doc,
                    tp,
                    te,
                    "floating-point number out of target range",
                )
                .with_index(bad_i));
            }
            return Ok(out);
        }
        let (val, scratch) = r.into_parts();
        let mut arr = val.array()?;
        let mut out = Vec::new();
        let mut idx = 0usize;
        while let Some(elem) = arr.next_value()? {
            let v = Self::json_deserialize(CodecReader::new(elem, scratch))
                .map_err(|e| e.with_index(idx))?;
            fast_push(&mut out, v);
            idx += 1;
        }
        Ok(out)
    }
}

#[inline]
fn next_tuple_elem<'c, 'de, 's, 'b, T: JsonDeserialize<'de>>(
    arr: &mut ArrayCursor<'c, 'de, 's>,
    scratch: &'b mut Vec<u8>,
    idx: usize,
) -> Result<T, CodecError> {
    let (doc, tp, te) = arr.doc_and_tok();
    let elem = arr.next_value()?.ok_or_else(|| {
        CodecError::at_tok(doc, tp, te, "fewer elements in JSON array than tuple arity")
    })?;
    T::json_deserialize(CodecReader::new(elem, scratch)).map_err(|e| e.with_index(idx))
}

impl<T0: JsonSerialize, T1: JsonSerialize> JsonSerialize for (T0, T1) {
    const MIN_JSON_BYTES: usize = 3 + T0::MIN_JSON_BYTES + T1::MIN_JSON_BYTES;

    #[inline(always)]
    fn byte_hint(&self) -> usize {
        3 + self.0.byte_hint() + self.1.byte_hint()
    }

    #[inline(always)]
    fn json_serialize<const PRETTY: bool>(
        &self,
        w: &mut CodecWriter<'_, PRETTY>,
    ) -> Result<(), CodecError> {
        if !PRETTY && let (Some(a), Some(b)) = (self.0.__as_f64(), self.1.__as_f64()) {
            if !a.is_finite() || !b.is_finite() {
                return Err(CodecError::non_finite_float());
            }
            w.raw.ensure(2 * F64_BUF_SLACK + 8);
            unsafe {
                let mut p = w.raw.ptr;
                *p = b'[';
                p = write_f64_pair_ptr(p.add(1), a, b);
                *p = b']';
                w.raw.ptr = p.add(1);
            }
            return Ok(());
        }
        w.__tuple_open();
        self.0.json_serialize(w)?;
        w.__tuple_sep();
        self.1.json_serialize(w)?;
        w.__tuple_close();
        Ok(())
    }

    #[inline]
    fn json_serialize_slice<const PRETTY: bool>(
        items: &[Self],
        w: &mut CodecWriter<'_, PRETTY>,
    ) -> Result<(), CodecError> {
        if !PRETTY
            && !items.is_empty()
            && items[0].0.__as_f64().is_some()
            && items[0].1.__as_f64().is_some()
        {
            w.raw
                .ensure(items.len().min(32) * 52 + 2 * F64_BUF_SLACK + 16);
            let (mut p, mut end) = (w.raw.ptr, w.raw.end);
            unsafe {
                *p = b'[';
                p = p.add(1);
                for (i, pair) in items.iter().enumerate() {
                    let a = pair.0.__as_f64().unwrap_or(0.0);
                    let b = pair.1.__as_f64().unwrap_or(0.0);
                    if !a.is_finite() || !b.is_finite() {
                        w.raw.ptr = p;
                        return Err(CodecError::non_finite_float());
                    }
                    if (end as usize).wrapping_sub(p as usize) < 2 * F64_BUF_SLACK + 12 {
                        w.raw.ptr = p;
                        w.raw
                            .ensure((items.len() - i).min(32) * 52 + 2 * F64_BUF_SLACK + 16);
                        (p, end) = (w.raw.ptr, w.raw.end);
                    }
                    if i > 0 {
                        *p = b',';
                        p = p.add(1);
                    }
                    *p = b'[';
                    p = write_f64_pair_ptr(p.add(1), a, b);
                    *p = b']';
                    p = p.add(1);
                }
                *p = b']';
                w.raw.ptr = p.add(1);
            }
            return Ok(());
        }
        if items.is_empty() {
            w.raw.write_bytes_short(b"[]");
            return Ok(());
        }
        w.write_seq(items)
    }
}

impl<'de, T0: JsonDeserialize<'de>, T1: JsonDeserialize<'de>> JsonDeserialize<'de> for (T0, T1) {
    #[inline]
    fn json_deserialize(r: CodecReader<'_, 'de, '_, '_>) -> Result<Self, CodecError> {
        let (val, scratch) = r.into_parts();
        let mut arr = val.array()?;
        let v0 = next_tuple_elem::<T0>(&mut arr, scratch, 0)?;
        let v1 = next_tuple_elem::<T1>(&mut arr, scratch, 1)?;
        let (doc, tp, te) = arr.doc_and_tok();
        if arr.next_value()?.is_some() {
            return Err(CodecError::at_tok(
                doc,
                tp,
                te,
                "trailing elements in JSON tuple array",
            ));
        }
        Ok((v0, v1))
    }

    #[inline]
    fn json_deserialize_vec(r: CodecReader<'_, 'de, '_, '_>) -> Result<Vec<Self>, CodecError> {
        if T0::__from_f64(0.0).is_some() && T1::__from_f64(0.0).is_some() {
            let (val, _) = r.into_parts();
            let (doc, tp, te) = val.doc_and_tok();
            let mut arr = val.array()?;
            let mut out = Vec::with_capacity(16);
            let mut overflow_idx: Option<usize> = None;
            let mut idx = 0usize;
            arr.for_each_f64_pair(|x, y| {
                if let (Some(a), Some(b)) = (T0::__from_f64(x), T1::__from_f64(y)) {
                    fast_push(&mut out, (a, b));
                } else if overflow_idx.is_none() {
                    overflow_idx = Some(idx);
                }
                idx += 1;
            })?;
            if let Some(bad_i) = overflow_idx {
                return Err(CodecError::at_tok(
                    doc,
                    tp,
                    te,
                    "floating-point number out of target range",
                )
                .with_index(bad_i));
            }
            return Ok(out);
        }
        let (val, scratch) = r.into_parts();
        let mut arr = val.array()?;
        let mut out = Vec::new();
        let mut idx = 0usize;
        while let Some(elem) = arr.next_value()? {
            let v = Self::json_deserialize(CodecReader::new(elem, scratch))
                .map_err(|e| e.with_index(idx))?;
            fast_push(&mut out, v);
            idx += 1;
        }
        Ok(out)
    }
}

impl<T0: JsonSerialize> JsonSerialize for (T0,) {
    const MIN_JSON_BYTES: usize = 2 + T0::MIN_JSON_BYTES;
    #[inline]
    fn json_serialize<const PRETTY: bool>(
        &self,
        w: &mut CodecWriter<'_, PRETTY>,
    ) -> Result<(), CodecError> {
        w.__tuple_open();
        self.0.json_serialize(w)?;
        w.__tuple_close();
        Ok(())
    }
}

impl<'de, T0: JsonDeserialize<'de>> JsonDeserialize<'de> for (T0,) {
    #[inline]
    fn json_deserialize(r: CodecReader<'_, 'de, '_, '_>) -> Result<Self, CodecError> {
        let (val, scratch) = r.into_parts();
        let mut arr = val.array()?;
        let v0 = next_tuple_elem::<T0>(&mut arr, scratch, 0)?;
        let (doc, tp, te) = arr.doc_and_tok();
        if arr.next_value()?.is_some() {
            return Err(CodecError::at_tok(
                doc,
                tp,
                te,
                "trailing elements in JSON tuple array",
            ));
        }
        Ok((v0,))
    }
}

macro_rules! impl_tuple {
    ($(($t0:ident : $i0:tt $(, $t:ident : $i:tt)+)),* $(,)?) => {
        $(
            impl<$t0: JsonSerialize $(, $t: JsonSerialize)+> JsonSerialize for ($t0 $(, $t)+) {
                const MIN_JSON_BYTES: usize = 2 + $t0::MIN_JSON_BYTES $(+ 1 + $t::MIN_JSON_BYTES)+;

                #[inline]
                fn byte_hint(&self) -> usize {
                    2 + self.$i0.byte_hint() $(+ 1 + self.$i.byte_hint())+
                }

                #[inline]
                fn json_serialize<const PRETTY: bool>(
                    &self,
                    w: &mut CodecWriter<'_, PRETTY>,
                ) -> Result<(), CodecError> {
                    w.__tuple_open();
                    self.$i0.json_serialize(w)?;
                    $(
                        w.__tuple_sep();
                        self.$i.json_serialize(w)?;
                    )+
                    w.__tuple_close();
                    Ok(())
                }
            }

            impl<'de, $t0: JsonDeserialize<'de> $(, $t: JsonDeserialize<'de>)+> JsonDeserialize<'de> for ($t0 $(, $t)+) {
                #[inline]
                #[allow(non_snake_case)]
                fn json_deserialize(r: CodecReader<'_, 'de, '_, '_>) -> Result<Self, CodecError> {
                    let (val, scratch) = r.into_parts();
                    let mut arr = val.array()?;
                    let v0 = next_tuple_elem::<$t0>(&mut arr, scratch, $i0)?;
                    $(let $t = next_tuple_elem::<$t>(&mut arr, scratch, $i)?;)+
                    let (doc, tp, te) = arr.doc_and_tok();
                    if arr.next_value()?.is_some() {
                        return Err(CodecError::at_tok(doc, tp, te, "trailing elements in JSON tuple array"));
                    }
                    Ok((v0 $(, $t)+))
                }
            }
        )*
    };
}

impl_tuple!(
    (T0: 0, T1: 1, T2: 2),
    (T0: 0, T1: 1, T2: 2, T3: 3),
    (T0: 0, T1: 1, T2: 2, T3: 3, T4: 4),
    (T0: 0, T1: 1, T2: 2, T3: 3, T4: 4, T5: 5),
    (T0: 0, T1: 1, T2: 2, T3: 3, T4: 4, T5: 5, T6: 6),
    (T0: 0, T1: 1, T2: 2, T3: 3, T4: 4, T5: 5, T6: 6, T7: 7),
    (T0: 0, T1: 1, T2: 2, T3: 3, T4: 4, T5: 5, T6: 6, T7: 7, T8: 8),
    (T0: 0, T1: 1, T2: 2, T3: 3, T4: 4, T5: 5, T6: 6, T7: 7, T8: 8, T9: 9),
    (T0: 0, T1: 1, T2: 2, T3: 3, T4: 4, T5: 5, T6: 6, T7: 7, T8: 8, T9: 9, T10: 10),
    (T0: 0, T1: 1, T2: 2, T3: 3, T4: 4, T5: 5, T6: 6, T7: 7, T8: 8, T9: 9, T10: 10, T11: 11),
);

impl JsonMapKeyEncode for str {
    #[inline(always)]
    fn encode_map_key<const PRETTY: bool>(
        &self,
        w: &mut CodecWriter<'_, PRETTY>,
    ) -> Result<(), CodecError> {
        w.write_dynamic_key(self);
        Ok(())
    }
}

impl<T: JsonMapKeyEncode + ?Sized> JsonMapKeyEncode for &T {
    #[inline(always)]
    fn encode_map_key<const PRETTY: bool>(
        &self,
        w: &mut CodecWriter<'_, PRETTY>,
    ) -> Result<(), CodecError> {
        (**self).encode_map_key(w)
    }
}

impl JsonMapKeyEncode for String {
    #[inline(always)]
    fn encode_map_key<const PRETTY: bool>(
        &self,
        w: &mut CodecWriter<'_, PRETTY>,
    ) -> Result<(), CodecError> {
        w.write_dynamic_key(self.as_str());
        Ok(())
    }
}

impl JsonMapKeyEncode for Cow<'_, str> {
    #[inline(always)]
    fn encode_map_key<const PRETTY: bool>(
        &self,
        w: &mut CodecWriter<'_, PRETTY>,
    ) -> Result<(), CodecError> {
        w.write_dynamic_key(self.as_ref());
        Ok(())
    }
}

impl JsonMapKeyEncode for bool {
    #[inline(always)]
    fn encode_map_key<const PRETTY: bool>(
        &self,
        w: &mut CodecWriter<'_, PRETTY>,
    ) -> Result<(), CodecError> {
        w.raw
            .write_bytes_short(if *self { b"\"true\":" } else { b"\"false\":" });
        Ok(())
    }
}

impl JsonMapKeyEncode for char {
    #[inline(always)]
    fn encode_map_key<const PRETTY: bool>(
        &self,
        w: &mut CodecWriter<'_, PRETTY>,
    ) -> Result<(), CodecError> {
        let mut buf = [0u8; 4];
        w.write_dynamic_key(self.encode_utf8(&mut buf));
        Ok(())
    }
}

macro_rules! impl_int_map_key {
    (uint: $($uty:ty),* ; sint: $($sty:ty),* ; wide: $($wty:ty),*) => {
        $(
            impl JsonMapKeyEncode for $uty {
                #[inline(always)]
                fn encode_map_key<const PRETTY: bool>(
                    &self,
                    w: &mut CodecWriter<'_, PRETTY>,
                ) -> Result<(), CodecError> {
                    w.raw.ensure(28);
                    unsafe {
                        let mut p = w.raw.ptr;
                        *p = b'"';
                        p = write_u64_ptr(p.add(1), *self as u64);
                        *p = b'"';
                        *p.add(1) = b':';
                        w.raw.ptr = p.add(2);
                    }
                    Ok(())
                }
            }
            impl<'de> JsonMapKey<'de> for $uty {
                #[inline]
                fn decode_map_key(decoded: MapKeyStr<'de, '_>) -> Result<Self, CodecError> {
                    decoded
                        .as_str()
                        .parse::<$uty>()
                        .map_err(|_| CodecError::msg_static("invalid unsigned integer map key"))
                }
            }
        )*
        $(
            impl JsonMapKeyEncode for $sty {
                #[inline(always)]
                fn encode_map_key<const PRETTY: bool>(
                    &self,
                    w: &mut CodecWriter<'_, PRETTY>,
                ) -> Result<(), CodecError> {
                    w.raw.ensure(28);
                    unsafe {
                        let mut p = w.raw.ptr;
                        *p = b'"';
                        p = write_i64_ptr(p.add(1), *self as i64);
                        *p = b'"';
                        *p.add(1) = b':';
                        w.raw.ptr = p.add(2);
                    }
                    Ok(())
                }
            }
            impl<'de> JsonMapKey<'de> for $sty {
                #[inline]
                fn decode_map_key(decoded: MapKeyStr<'de, '_>) -> Result<Self, CodecError> {
                    decoded
                        .as_str()
                        .parse::<$sty>()
                        .map_err(|_| CodecError::msg_static("invalid signed integer map key"))
                }
            }
        )*
        $(
            impl JsonMapKeyEncode for $wty {
                #[inline]
                fn encode_map_key<const PRETTY: bool>(
                    &self,
                    w: &mut CodecWriter<'_, PRETTY>,
                ) -> Result<(), CodecError> {
                    let s = format!("{self}");
                    w.write_dynamic_key(&s);
                    Ok(())
                }
            }
            impl<'de> JsonMapKey<'de> for $wty {
                #[inline]
                fn decode_map_key(decoded: MapKeyStr<'de, '_>) -> Result<Self, CodecError> {
                    decoded
                        .as_str()
                        .parse::<$wty>()
                        .map_err(|_| CodecError::msg_static("invalid 128-bit integer map key"))
                }
            }
        )*
    };
}

impl_int_map_key!(
    uint: u8, u16, u32, u64, usize ;
    sint: i8, i16, i32, i64, isize ;
    wide: u128, i128
);

impl<'de> JsonMapKey<'de> for &'de str {
    #[inline(always)]
    fn decode_map_key(decoded: MapKeyStr<'de, '_>) -> Result<Self, CodecError> {
        match decoded {
            MapKeyStr::Borrowed(s) => Ok(s),
            MapKeyStr::Unescaped(_) => Err(CodecError::msg_static(
                "cannot borrow escaped JSON map key as &str; use Cow<str> or String",
            )),
        }
    }
}

impl<'de> JsonMapKey<'de> for String {
    #[inline(always)]
    fn decode_map_key(decoded: MapKeyStr<'de, '_>) -> Result<Self, CodecError> {
        Ok(decoded.as_str().to_owned())
    }
}

impl<'de> JsonMapKey<'de> for Cow<'de, str> {
    #[inline(always)]
    fn decode_map_key(decoded: MapKeyStr<'de, '_>) -> Result<Self, CodecError> {
        match decoded {
            MapKeyStr::Borrowed(s) => Ok(Cow::Borrowed(s)),
            MapKeyStr::Unescaped(s) => Ok(Cow::Owned(s.to_owned())),
        }
    }
}

impl<'de> JsonMapKey<'de> for bool {
    #[inline]
    fn decode_map_key(decoded: MapKeyStr<'de, '_>) -> Result<Self, CodecError> {
        match decoded.as_str() {
            "true" => Ok(true),
            "false" => Ok(false),
            _ => Err(CodecError::msg_static("invalid boolean map key")),
        }
    }
}

impl<'de> JsonMapKey<'de> for char {
    #[inline]
    fn decode_map_key(decoded: MapKeyStr<'de, '_>) -> Result<Self, CodecError> {
        let mut chars = decoded.as_str().chars();
        let ch = chars
            .next()
            .ok_or_else(|| CodecError::msg_static("empty char map key"))?;
        if chars.next().is_some() {
            return Err(CodecError::msg_static("multi-character map key"));
        }
        Ok(ch)
    }
}

impl<K: JsonMapKeyEncode, V: JsonSerialize> JsonSerialize for BTreeMap<K, V> {
    const MIN_JSON_BYTES: usize = 2;
    #[inline]
    fn byte_hint(&self) -> usize {
        2 + self.len().saturating_mul(8 + V::MIN_JSON_BYTES)
    }
    #[inline]
    fn json_serialize<const PRETTY: bool>(
        &self,
        w: &mut CodecWriter<'_, PRETTY>,
    ) -> Result<(), CodecError> {
        w.write_map(self)
    }
}

impl<'de, K: JsonMapKey<'de> + Ord, V: JsonDeserialize<'de>> JsonDeserialize<'de>
    for BTreeMap<K, V>
{
    #[inline]
    fn json_deserialize(r: CodecReader<'_, 'de, '_, '_>) -> Result<Self, CodecError> {
        let (val, scratch) = r.into_parts();
        let mut obj = val.object()?;
        let mut key_buf = Vec::new();
        let mut map = BTreeMap::new();
        while let Some((decoded, fval)) = obj.next_field_decoded(&mut key_buf)? {
            let mk = match decoded {
                DecodedStr::Borrowed(s) => MapKeyStr::Borrowed(s),
                DecodedStr::Unescaped(s) => MapKeyStr::Unescaped(s),
            };
            let k = K::decode_map_key(mk)?;
            let v = match V::json_deserialize(CodecReader::new(fval, scratch)) {
                Ok(v) => v,
                Err(e) => return Err(e.with_field(mk.as_str())),
            };
            map.insert(k, v);
        }
        Ok(map)
    }
}

impl<T: JsonSerialize> JsonSerialize for BTreeSet<T> {
    const MIN_JSON_BYTES: usize = 2;
    #[inline]
    fn byte_hint(&self) -> usize {
        2 + self.len().saturating_mul(T::MIN_JSON_BYTES + 1)
    }
    #[inline]
    fn json_serialize<const PRETTY: bool>(
        &self,
        w: &mut CodecWriter<'_, PRETTY>,
    ) -> Result<(), CodecError> {
        w.write_seq(self)
    }
}

impl<'de, T: JsonDeserialize<'de> + Ord> JsonDeserialize<'de> for BTreeSet<T> {
    #[inline]
    fn json_deserialize(r: CodecReader<'_, 'de, '_, '_>) -> Result<Self, CodecError> {
        let (val, scratch) = r.into_parts();
        let mut arr = val.array()?;
        let mut set = BTreeSet::new();
        while let Some(elem) = arr.next_value()? {
            set.insert(T::json_deserialize(CodecReader::new(elem, scratch))?);
        }
        Ok(set)
    }
}

#[cfg(feature = "std")]
#[cfg_attr(docsrs, doc(cfg(feature = "std")))]
impl<K: JsonMapKeyEncode, V: JsonSerialize, S> JsonSerialize
    for std::collections::HashMap<K, V, S>
{
    const MIN_JSON_BYTES: usize = 2;
    #[inline]
    fn byte_hint(&self) -> usize {
        2 + self.len().saturating_mul(8 + V::MIN_JSON_BYTES)
    }
    #[inline]
    fn json_serialize<const PRETTY: bool>(
        &self,
        w: &mut CodecWriter<'_, PRETTY>,
    ) -> Result<(), CodecError> {
        w.write_map(self)
    }
}

#[cfg(feature = "std")]
#[cfg_attr(docsrs, doc(cfg(feature = "std")))]
impl<'de, K, V, S> JsonDeserialize<'de> for std::collections::HashMap<K, V, S>
where
    K: JsonMapKey<'de> + Eq + Hash,
    V: JsonDeserialize<'de>,
    S: core::hash::BuildHasher + Default,
{
    #[inline]
    fn json_deserialize(r: CodecReader<'_, 'de, '_, '_>) -> Result<Self, CodecError> {
        let (val, scratch) = r.into_parts();
        let mut obj = val.object()?;
        let mut key_buf = Vec::new();
        let mut map = std::collections::HashMap::with_capacity_and_hasher(8, S::default());
        while let Some((decoded, fval)) = obj.next_field_decoded(&mut key_buf)? {
            let mk = match decoded {
                DecodedStr::Borrowed(s) => MapKeyStr::Borrowed(s),
                DecodedStr::Unescaped(s) => MapKeyStr::Unescaped(s),
            };
            let k = K::decode_map_key(mk)?;
            let v = match V::json_deserialize(CodecReader::new(fval, scratch)) {
                Ok(v) => v,
                Err(e) => return Err(e.with_field(mk.as_str())),
            };
            map.insert(k, v);
        }
        Ok(map)
    }
}

#[cfg(feature = "std")]
#[cfg_attr(docsrs, doc(cfg(feature = "std")))]
impl<T: JsonSerialize, S> JsonSerialize for std::collections::HashSet<T, S> {
    const MIN_JSON_BYTES: usize = 2;
    #[inline]
    fn byte_hint(&self) -> usize {
        2 + self.len().saturating_mul(T::MIN_JSON_BYTES + 1)
    }
    #[inline]
    fn json_serialize<const PRETTY: bool>(
        &self,
        w: &mut CodecWriter<'_, PRETTY>,
    ) -> Result<(), CodecError> {
        w.write_seq(self)
    }
}

#[cfg(feature = "std")]
#[cfg_attr(docsrs, doc(cfg(feature = "std")))]
impl<'de, T, S> JsonDeserialize<'de> for std::collections::HashSet<T, S>
where
    T: JsonDeserialize<'de> + Eq + Hash,
    S: core::hash::BuildHasher + Default,
{
    #[inline]
    fn json_deserialize(r: CodecReader<'_, 'de, '_, '_>) -> Result<Self, CodecError> {
        let (val, scratch) = r.into_parts();
        let mut arr = val.array()?;
        let mut set = std::collections::HashSet::with_capacity_and_hasher(8, S::default());
        while let Some(elem) = arr.next_value()? {
            set.insert(T::json_deserialize(CodecReader::new(elem, scratch))?);
        }
        Ok(set)
    }
}

#[doc(hidden)]
#[macro_export]
macro_rules! __impl_derive_json {
    // ── Trait impl header helpers (unifies 0-generic, lifetime, type-generic, and lifetime+type-generic) ──
    (@emit_ser [] $Name:ident [] { $($body:tt)* }) => {
        impl $crate::codec::JsonSerialize for $Name { $($body)* }
    };
    (@emit_ser [$($ig:tt)+] $Name:ident [$($ta:tt)*] { $($body:tt)* }) => {
        impl<$($ig)+> $crate::codec::JsonSerialize for $Name $($ta)* { $($body)* }
    };
    (@emit_de [$($dg:tt)+] [$de:lifetime] $Name:ident [$($ta:tt)*] { $($body:tt)* }) => {
        impl<$($dg)+> $crate::codec::JsonDeserialize<$de> for $Name $($ta)* { $($body)* }
    };

    // ── Field value helpers by serialization / missing mode ──
    (@field_min_bytes [always] $ty:ty, [$($wire:tt)+]) => {
        4 + ($($wire)+).len() + <$ty as $crate::codec::JsonSerialize>::MIN_JSON_BYTES
    };
    (@field_min_bytes $cond:tt $ty:ty, [$($wire:tt)+]) => { 0 };

    (@field_hint [always] $self:ident . $f:ident : $ty:ty, [$($wire:tt)+]) => {
        4 + ($($wire)+).len() + $crate::codec::JsonSerialize::byte_hint(&$self.$f)
    };
    (@field_hint [skip_none] $self:ident . $f:ident : $ty:ty, [$($wire:tt)+]) => {
        if ::core::option::Option::is_none(&$self.$f) {
            0
        } else {
            4 + ($($wire)+).len() + $crate::codec::JsonSerialize::byte_hint(&$self.$f)
        }
    };
    (@field_hint [skip_if($pred:path)] $self:ident . $f:ident : $ty:ty, [$($wire:tt)+]) => {
        if ($pred)(&$self.$f) {
            0
        } else {
            4 + ($($wire)+).len() + $crate::codec::JsonSerialize::byte_hint(&$self.$f)
        }
    };
    (@field_hint [skip_all] $self:ident . $f:ident : $ty:ty, [$($wire:tt)+]) => { 0 };

    (@ser_cond_field [always] $val_ref:expr, [$($wire:tt)+], $w:ident, $wrote:ident) => {{
        if !$wrote {
            $wrote = true;
            $w.__struct_field_first(
                ::core::concat!("{\"", $($wire)+, "\":").as_bytes(),
                ::core::concat!("\"", $($wire)+, "\": ").as_bytes(),
            );
        } else {
            $w.__struct_field_next(
                ::core::concat!(",\"", $($wire)+, "\":").as_bytes(),
                ::core::concat!("\"", $($wire)+, "\": ").as_bytes(),
            );
        }
        $crate::codec::JsonSerialize::json_serialize($val_ref, $w)?;
    }};
    (@ser_cond_field [skip_none] $val_ref:expr, [$($wire:tt)+], $w:ident, $wrote:ident) => {{
        if !::core::option::Option::is_none($val_ref) {
            if !$wrote {
                $wrote = true;
                $w.__struct_field_first(
                    ::core::concat!("{\"", $($wire)+, "\":").as_bytes(),
                    ::core::concat!("\"", $($wire)+, "\": ").as_bytes(),
                );
            } else {
                $w.__struct_field_next(
                    ::core::concat!(",\"", $($wire)+, "\":").as_bytes(),
                    ::core::concat!("\"", $($wire)+, "\": ").as_bytes(),
                );
            }
            $crate::codec::JsonSerialize::json_serialize($val_ref, $w)?;
        }
    }};
    (@ser_cond_field [skip_if($pred:path)] $val_ref:expr, [$($wire:tt)+], $w:ident, $wrote:ident) => {{
        if !($pred)($val_ref) {
            if !$wrote {
                $wrote = true;
                $w.__struct_field_first(
                    ::core::concat!("{\"", $($wire)+, "\":").as_bytes(),
                    ::core::concat!("\"", $($wire)+, "\": ").as_bytes(),
                );
            } else {
                $w.__struct_field_next(
                    ::core::concat!(",\"", $($wire)+, "\":").as_bytes(),
                    ::core::concat!("\"", $($wire)+, "\": ").as_bytes(),
                );
            }
            $crate::codec::JsonSerialize::json_serialize($val_ref, $w)?;
        }
    }};
    (@ser_cond_field [skip_all] $val_ref:expr, [$($wire:tt)+], $w:ident, $wrote:ident) => {};

    // After tag has already opened `{` (`$wrote == true` unconditionally):
    (@ser_after_tag [always] $val_ref:expr, [$($wire:tt)+], $w:ident) => {{
        $w.__struct_field_next(
            ::core::concat!(",\"", $($wire)+, "\":").as_bytes(),
            ::core::concat!("\"", $($wire)+, "\": ").as_bytes(),
        );
        $crate::codec::JsonSerialize::json_serialize($val_ref, $w)?;
    }};
    (@ser_after_tag [skip_none] $val_ref:expr, [$($wire:tt)+], $w:ident) => {{
        if !::core::option::Option::is_none($val_ref) {
            $w.__struct_field_next(
                ::core::concat!(",\"", $($wire)+, "\":").as_bytes(),
                ::core::concat!("\"", $($wire)+, "\": ").as_bytes(),
            );
            $crate::codec::JsonSerialize::json_serialize($val_ref, $w)?;
        }
    }};
    (@ser_after_tag [skip_if($pred:path)] $val_ref:expr, [$($wire:tt)+], $w:ident) => {{
        if !($pred)($val_ref) {
            $w.__struct_field_next(
                ::core::concat!(",\"", $($wire)+, "\":").as_bytes(),
                ::core::concat!("\"", $($wire)+, "\": ").as_bytes(),
            );
            $crate::codec::JsonSerialize::json_serialize($val_ref, $w)?;
        }
    }};
    (@ser_after_tag [skip_all] $val_ref:expr, [$($wire:tt)+], $w:ident) => {};

    (@de_slot_action [$de:lifetime] [skip_all] $slot:ident : $ty:ty, [$($wire:tt)+], $v:ident, $scratch:ident) => {{
        $v.skip();
    }};
    (@de_slot_action [$de:lifetime] $ser_mode:tt $slot:ident : $ty:ty, [$($wire:tt)+], $v:ident, $scratch:ident) => {{
        $slot = ::core::option::Option::Some(
            <$ty as $crate::codec::JsonDeserialize<$de>>::json_deserialize(
                $v.__with_scratch(&mut *$scratch),
            )
            .map_err(|__e| __e.with_field($($wire)+))?,
        );
    }};

    (@de_resolve_missing_res [$de:lifetime] [trait] $slot:ident : $ty:ty, [$($wire:tt)+]) => {
        match $slot {
            ::core::option::Option::Some(__val) => ::core::result::Result::Ok(__val),
            ::core::option::Option::None => {
                <$ty as $crate::codec::JsonDeserialize<$de>>::json_missing($($wire)+)
            }
        }
    };
    (@de_resolve_missing_res [$de:lifetime] [default] $slot:ident : $ty:ty, [$($wire:tt)+]) => {
        ::core::result::Result::<$ty, $crate::codec::CodecError>::Ok(match $slot {
            ::core::option::Option::Some(__val) => __val,
            ::core::option::Option::None => ::core::default::Default::default(),
        })
    };
    (@de_resolve_missing_res [$de:lifetime] [expr($def_expr:expr)] $slot:ident : $ty:ty, [$($wire:tt)+]) => {
        ::core::result::Result::<$ty, $crate::codec::CodecError>::Ok(match $slot {
            ::core::option::Option::Some(__val) => __val,
            ::core::option::Option::None => { $def_expr },
        })
    };

    // ── `#[json(...)]` field attribute TT-muncher ──
    (@munch_field_jattr () -> ($ctx:tt [$hc:ident] $parsed:tt $attrs:tt $wire:tt $als:tt $miss:tt $ser:tt { $($rem:tt)* })) => {
        $crate::__impl_derive_json!(@munch_fields $ctx [$hc] $parsed $attrs $wire $als $miss $ser { $($rem)* });
    };
    (@munch_field_jattr (, $($jr:tt)*) -> $st:tt) => {
        $crate::__impl_derive_json!(@munch_field_jattr ($($jr)*) -> $st);
    };
    (@munch_field_jattr (rename = $w:literal $($jr:tt)*) -> ($ctx:tt [$hc:ident] $parsed:tt $attrs:tt $old_w:tt $als:tt $miss:tt $ser:tt $rem:tt)) => {
        $crate::__impl_derive_json!(@munch_field_jattr ($($jr)*) -> ($ctx [$hc] $parsed $attrs [$w] $als $miss $ser $rem));
    };
    (@munch_field_jattr (alias = $a:literal $($jr:tt)*) -> ($ctx:tt [$hc:ident] $parsed:tt $attrs:tt $wire:tt [$($als:tt)*] $miss:tt $ser:tt $rem:tt)) => {
        $crate::__impl_derive_json!(@munch_field_jattr ($($jr)*) -> ($ctx [$hc] $parsed $attrs $wire [$($als)* [$a]] $miss $ser $rem));
    };
    (@munch_field_jattr (default = $e:expr , $($jr:tt)*) -> ($ctx:tt [$hc:ident] $parsed:tt $attrs:tt $wire:tt $als:tt $old_m:tt $ser:tt $rem:tt)) => {
        $crate::__impl_derive_json!(@munch_field_jattr ($($jr)*) -> ($ctx [$hc] $parsed $attrs $wire $als [expr($e)] $ser $rem));
    };
    (@munch_field_jattr (default = $e:expr) -> ($ctx:tt [$hc:ident] $parsed:tt $attrs:tt $wire:tt $als:tt $old_m:tt $ser:tt $rem:tt)) => {
        $crate::__impl_derive_json!(@munch_field_jattr () -> ($ctx [$hc] $parsed $attrs $wire $als [expr($e)] $ser $rem));
    };
    (@munch_field_jattr (default $($jr:tt)*) -> ($ctx:tt [$hc:ident] $parsed:tt $attrs:tt $wire:tt $als:tt $old_m:tt $ser:tt $rem:tt)) => {
        $crate::__impl_derive_json!(@munch_field_jattr ($($jr)*) -> ($ctx [$hc] $parsed $attrs $wire $als [default] $ser $rem));
    };
    (@munch_field_jattr (skip_serializing_if_none $($jr:tt)*) -> ($ctx:tt [$hc:ident] $parsed:tt $attrs:tt $wire:tt $als:tt $miss:tt $old_s:tt $rem:tt)) => {
        $crate::__impl_derive_json!(@munch_field_jattr ($($jr)*) -> ($ctx [true] $parsed $attrs $wire $als $miss [skip_none] $rem));
    };
    (@munch_field_jattr (skip_serializing_if = $p:path , $($jr:tt)*) -> ($ctx:tt [$hc:ident] $parsed:tt $attrs:tt $wire:tt $als:tt $miss:tt $old_s:tt $rem:tt)) => {
        $crate::__impl_derive_json!(@munch_field_jattr ($($jr)*) -> ($ctx [true] $parsed $attrs $wire $als $miss [skip_if($p)] $rem));
    };
    (@munch_field_jattr (skip_serializing_if = $p:path) -> ($ctx:tt [$hc:ident] $parsed:tt $attrs:tt $wire:tt $als:tt $miss:tt $old_s:tt $rem:tt)) => {
        $crate::__impl_derive_json!(@munch_field_jattr () -> ($ctx [true] $parsed $attrs $wire $als $miss [skip_if($p)] $rem));
    };
    (@munch_field_jattr (skip $($jr:tt)*) -> ($ctx:tt [$hc:ident] $parsed:tt $attrs:tt $wire:tt $als:tt [trait] $old_s:tt $rem:tt)) => {
        $crate::__impl_derive_json!(@munch_field_jattr ($($jr)*) -> ($ctx [true] $parsed $attrs $wire $als [default] [skip_all] $rem));
    };
    (@munch_field_jattr (skip $($jr:tt)*) -> ($ctx:tt [$hc:ident] $parsed:tt $attrs:tt $wire:tt $als:tt $miss:tt $old_s:tt $rem:tt)) => {
        $crate::__impl_derive_json!(@munch_field_jattr ($($jr)*) -> ($ctx [true] $parsed $attrs $wire $als $miss [skip_all] $rem));
    };

    // ── Named-field list TT-muncher (strips `#[json(...)]` from emitted struct/variant items) ──
    (@munch_fields $ctx:tt [$hc:ident] $parsed:tt $attrs:tt $wire:tt $als:tt $miss:tt $ser:tt {
        #[json($($j:tt)*)] $($rest:tt)*
    }) => {
        $crate::__impl_derive_json!(@munch_field_jattr ($($j)*) -> ($ctx [$hc] $parsed $attrs $wire $als $miss $ser { $($rest)* }));
    };
    (@munch_fields $ctx:tt [$hc:ident] $parsed:tt [$(#[$ca:meta])*] $wire:tt $als:tt $miss:tt $ser:tt {
        #[$m:meta] $($rest:tt)*
    }) => {
        $crate::__impl_derive_json!(@munch_fields $ctx [$hc] $parsed [$(#[$ca])* #[$m]] $wire $als $miss $ser { $($rest)* });
    };
    (@munch_fields $ctx:tt [$hc:ident] [$($parsed:tt)*] $attrs:tt [] $als:tt $miss:tt $ser:tt {
        $fvis:vis $fname:ident : $fty:ty , $($rest:tt)*
    }) => {
        $crate::__impl_derive_json!(@munch_fields $ctx [$hc] [
            $($parsed)*
            { attrs: $attrs, vis: $fvis, name: $fname, ty: $fty, wire: [::core::stringify!($fname)], aliases: $als, miss: $miss, ser: $ser }
        ] [] [] [] [trait] [always] { $($rest)* });
    };
    (@munch_fields $ctx:tt [$hc:ident] [$($parsed:tt)*] $attrs:tt [$w:literal] $als:tt $miss:tt $ser:tt {
        $fvis:vis $fname:ident : $fty:ty , $($rest:tt)*
    }) => {
        $crate::__impl_derive_json!(@munch_fields $ctx [$hc] [
            $($parsed)*
            { attrs: $attrs, vis: $fvis, name: $fname, ty: $fty, wire: [$w], aliases: $als, miss: $miss, ser: $ser }
        ] [] [] [] [trait] [always] { $($rest)* });
    };
    (@munch_fields $ctx:tt [$hc:ident] [$($parsed:tt)*] $attrs:tt [] $als:tt $miss:tt $ser:tt {
        $fvis:vis $fname:ident : $fty:ty
    }) => {
        $crate::__impl_derive_json!(@finish_fields $ctx [$hc] [
            $($parsed)*
            { attrs: $attrs, vis: $fvis, name: $fname, ty: $fty, wire: [::core::stringify!($fname)], aliases: $als, miss: $miss, ser: $ser }
        ]);
    };
    (@munch_fields $ctx:tt [$hc:ident] [$($parsed:tt)*] $attrs:tt [$w:literal] $als:tt $miss:tt $ser:tt {
        $fvis:vis $fname:ident : $fty:ty
    }) => {
        $crate::__impl_derive_json!(@finish_fields $ctx [$hc] [
            $($parsed)*
            { attrs: $attrs, vis: $fvis, name: $fname, ty: $fty, wire: [$w], aliases: $als, miss: $miss, ser: $ser }
        ]);
    };
    (@munch_fields $ctx:tt [$hc:ident] $parsed:tt [] [] [] [trait] [always] {}) => {
        $crate::__impl_derive_json!(@finish_fields $ctx [$hc] $parsed);
    };

    // ── Finish named-field struct emission & trait generation ──
    (@finish_fields (struct_def [$(#[$smeta:meta])*] $svis:vis $Name:ident [$($decl_gen:tt)*] $ig:tt $dg:tt $ta:tt $delt:tt) [$hc:ident] [
        $({ attrs: [$(#[$fa:meta])*], vis: $fv:vis, name: $fnm:ident, ty: $fty:ty, wire: $fw:tt, aliases: $fal:tt, miss: $fms:tt, ser: $fsr:tt })*
    ]) => {
        $(#[$smeta])*
        $svis struct $Name $($decl_gen)* {
            $(
                $(#[$fa])*
                $fv $fnm : $fty,
            )*
        }
        $crate::__impl_derive_json!(@emit_named_struct_impls $Name $ig $dg $ta $delt [$hc] [
            $({ name: $fnm, ty: $fty, wire: $fw, aliases: $fal, miss: $fms, ser: $fsr })*
        ]);
    };
    (@finish_fields (struct_impl_only $Name:ident $ig:tt $dg:tt $ta:tt $delt:tt) [$hc:ident] [
        $({ attrs: $fa:tt, vis: $fv:vis, name: $fnm:ident, ty: $fty:ty, wire: $fw:tt, aliases: $fal:tt, miss: $fms:tt, ser: $fsr:tt })*
    ]) => {
        $crate::__impl_derive_json!(@emit_named_struct_impls $Name $ig $dg $ta $delt [$hc] [
            $({ name: $fnm, ty: $fty, wire: $fw, aliases: $fal, miss: $fms, ser: $fsr })*
        ]);
    };

    // Empty named-field struct `{}`:
    (@emit_named_struct_impls $Name:ident $ig:tt $dg:tt $ta:tt [$de:lifetime] [$hc:ident] []) => {
        $crate::__impl_derive_json!(@emit_ser $ig $Name $ta {
            const MIN_JSON_BYTES: usize = 2;
            #[inline(always)]
            fn json_serialize<const PRETTY: bool>(
                &self,
                w: &mut $crate::codec::CodecWriter<'_, PRETTY>,
            ) -> ::core::result::Result<(), $crate::codec::CodecError> {
                w.__struct_empty();
                ::core::result::Result::Ok(())
            }
        });
        $crate::__impl_derive_json!(@emit_de $dg [$de] $Name $ta {
            #[inline(always)]
            fn json_deserialize(
                r: $crate::codec::CodecReader<'_, $de, '_, '_>,
            ) -> ::core::result::Result<Self, $crate::codec::CodecError> {
                let (mut __obj, _) = r.__begin_object()?;
                if !__obj.__try_close() {
                    let mut __kb = $crate::codec::__new_vec();
                    while let ::core::option::Option::Some((_, __v)) = __obj.__next_field(&mut __kb)? {
                        __v.skip();
                    }
                }
                ::core::result::Result::Ok($Name {})
            }
        });
    };

    // Unconditional fast-path named-field struct (`$has_cond == false`):
    (@emit_named_struct_impls $Name:ident $ig:tt $dg:tt $ta:tt [$de:lifetime] [false] [
        { name: $f0:ident, ty: $t0:ty, wire: [$($w0:tt)+], aliases: [$([$($al0:tt)+])*], miss: $m0:tt, ser: [always] }
        $({ name: $f:ident, ty: $t:ty, wire: [$($w:tt)+], aliases: [$([$($al:tt)+])*], miss: $m:tt, ser: [always] })*
    ]) => {
        $crate::__impl_derive_json!(@emit_ser $ig $Name $ta {
            const MIN_JSON_BYTES: usize = 2
                + 4 + ($($w0)+).len() + <$t0 as $crate::codec::JsonSerialize>::MIN_JSON_BYTES
                $(+ 4 + ($($w)+).len() + <$t as $crate::codec::JsonSerialize>::MIN_JSON_BYTES)*;

            #[inline(always)]
            fn byte_hint(&self) -> usize {
                2 + 4 + ($($w0)+).len() + $crate::codec::JsonSerialize::byte_hint(&self.$f0)
                $(+ 4 + ($($w)+).len() + $crate::codec::JsonSerialize::byte_hint(&self.$f))*
            }

            #[inline(always)]
            fn json_serialize<const PRETTY: bool>(
                &self,
                w: &mut $crate::codec::CodecWriter<'_, PRETTY>,
            ) -> ::core::result::Result<(), $crate::codec::CodecError> {
                w.__struct_field_first(
                    ::core::concat!("{\"", $($w0)+, "\":").as_bytes(),
                    ::core::concat!("\"", $($w0)+, "\": ").as_bytes(),
                );
                <$t0 as $crate::codec::JsonSerialize>::json_serialize(&self.$f0, w)?;
                $(
                    w.__struct_field_next(
                        ::core::concat!(",\"", $($w)+, "\":").as_bytes(),
                        ::core::concat!("\"", $($w)+, "\": ").as_bytes(),
                    );
                    <$t as $crate::codec::JsonSerialize>::json_serialize(&self.$f, w)?;
                )*
                w.__struct_end();
                ::core::result::Result::Ok(())
            }
        });

        $crate::__impl_derive_json!(@emit_de $dg [$de] $Name $ta {
            #[inline(always)]
            #[allow(non_snake_case)]
            fn json_deserialize(
                r: $crate::codec::CodecReader<'_, $de, '_, '_>,
            ) -> ::core::result::Result<Self, $crate::codec::CodecError> {
                let (mut __obj, __scratch) = r.__begin_object()?;
                let mut $f0: ::core::option::Option<$t0> = ::core::option::Option::None;
                $(let mut $f: ::core::option::Option<$t> = ::core::option::Option::None;)*
                'fast: {
                    $f0 = match __obj.__try_first(::core::concat!("\"", $($w0)+, "\":").as_bytes()) {
                        ::core::option::Option::Some(__v) => ::core::option::Option::Some(
                            <$t0 as $crate::codec::JsonDeserialize<$de>>::json_deserialize(
                                __v.__with_scratch(&mut *__scratch),
                            )
                            .map_err(|__e| __e.with_field($($w0)+))?,
                        ),
                        ::core::option::Option::None => break 'fast,
                    };
                    $(
                        $f = match __obj.__try_next(::core::concat!("\"", $($w)+, "\":").as_bytes()) {
                            ::core::option::Option::Some(__v) => ::core::option::Option::Some(
                                <$t as $crate::codec::JsonDeserialize<$de>>::json_deserialize(
                                    __v.__with_scratch(&mut *__scratch),
                                )
                                .map_err(|__e| __e.with_field($($w)+))?,
                            ),
                            ::core::option::Option::None => break 'fast,
                        };
                    )*
                    if __obj.__try_close() {
                        return ::core::result::Result::Ok($Name {
                            $f0: match $f0 {
                                ::core::option::Option::Some(__val) => __val,
                                ::core::option::Option::None => ::core::unreachable!(),
                            },
                            $(
                                $f: match $f {
                                    ::core::option::Option::Some(__val) => __val,
                                    ::core::option::Option::None => ::core::unreachable!(),
                                },
                            )*
                        });
                    }
                }
                let mut __kb = $crate::codec::__new_vec();
                while let ::core::option::Option::Some((__k, __v)) = __obj.__next_field(&mut __kb)? {
                    match __k {
                        $($w0)+ $(| $($al0)+)* => {
                            $f0 = ::core::option::Option::Some(
                                <$t0 as $crate::codec::JsonDeserialize<$de>>::json_deserialize(
                                    __v.__with_scratch(&mut *__scratch),
                                )
                                .map_err(|__e| __e.with_field($($w0)+))?,
                            );
                        }
                        $(
                            $($w)+ $(| $($al)+)* => {
                                $f = ::core::option::Option::Some(
                                    <$t as $crate::codec::JsonDeserialize<$de>>::json_deserialize(
                                        __v.__with_scratch(&mut *__scratch),
                                    )
                                    .map_err(|__e| __e.with_field($($w)+))?,
                                );
                            }
                        )*
                        _ => __v.skip(),
                    }
                }
                ::core::result::Result::Ok($Name {
                    $f0: $crate::__impl_derive_json!(@de_resolve_missing_res [$de] $m0 $f0 : $t0, [$($w0)+])?,
                    $(
                        $f: $crate::__impl_derive_json!(@de_resolve_missing_res [$de] $m $f : $t, [$($w)+])?,
                    )*
                })
            }
        });
    };

    // Conditional named-field struct (`$has_cond == true`: supports `skip_serializing_if_none`, `skip_serializing_if`, `skip`):
    (@emit_named_struct_impls $Name:ident $ig:tt $dg:tt $ta:tt [$de:lifetime] [true] [
        $({ name: $f:ident, ty: $t:ty, wire: [$($w:tt)+], aliases: [$([$($al:tt)+])*], miss: $m:tt, ser: $s:tt })+
    ]) => {
        $crate::__impl_derive_json!(@emit_ser $ig $Name $ta {
            const MIN_JSON_BYTES: usize = 2
                $(+ $crate::__impl_derive_json!(@field_min_bytes $s $t, [$($w)+]))+;

            #[inline]
            fn byte_hint(&self) -> usize {
                2 $(+ $crate::__impl_derive_json!(@field_hint $s self . $f : $t, [$($w)+]))+
            }

            #[inline]
            fn json_serialize<const PRETTY: bool>(
                &self,
                w: &mut $crate::codec::CodecWriter<'_, PRETTY>,
            ) -> ::core::result::Result<(), $crate::codec::CodecError> {
                let mut __wrote = false;
                $(
                    $crate::__impl_derive_json!(@ser_cond_field $s &self.$f, [$($w)+], w, __wrote);
                )+
                if __wrote {
                    w.__struct_end();
                } else {
                    w.__struct_empty();
                }
                ::core::result::Result::Ok(())
            }
        });

        $crate::__impl_derive_json!(@emit_de $dg [$de] $Name $ta {
            #[inline]
            #[allow(non_snake_case, unused_mut)]
            fn json_deserialize(
                r: $crate::codec::CodecReader<'_, $de, '_, '_>,
            ) -> ::core::result::Result<Self, $crate::codec::CodecError> {
                let (mut __obj, __scratch) = r.__begin_object()?;
                $(let mut $f: ::core::option::Option<$t> = ::core::option::Option::None;)+
                let mut __kb = $crate::codec::__new_vec();
                while let ::core::option::Option::Some((__k, __v)) = __obj.__next_field(&mut __kb)? {
                    match __k {
                        $(
                            $($w)+ $(| $($al)+)* => {
                                $crate::__impl_derive_json!(@de_slot_action [$de] $s $f : $t, [$($w)+], __v, __scratch);
                            }
                        )+
                        _ => __v.skip(),
                    }
                }
                ::core::result::Result::Ok($Name {
                    $(
                        $f: $crate::__impl_derive_json!(@de_resolve_missing_res [$de] $m $f : $t, [$($w)+])?,
                    )+
                })
            }
        });
    };

    // ── Unit, Newtype, and Tuple Struct trait emitters ──
    (@emit_unit_struct $Name:ident $ig:tt $dg:tt $ta:tt [$de:lifetime]) => {
        $crate::__impl_derive_json!(@emit_ser $ig $Name $ta {
            const MIN_JSON_BYTES: usize = 4;
            #[inline(always)]
            fn json_serialize<const PRETTY: bool>(
                &self,
                w: &mut $crate::codec::CodecWriter<'_, PRETTY>,
            ) -> ::core::result::Result<(), $crate::codec::CodecError> {
                w.write_null();
                ::core::result::Result::Ok(())
            }
        });
        $crate::__impl_derive_json!(@emit_de $dg [$de] $Name $ta {
            #[inline(always)]
            fn json_deserialize(
                r: $crate::codec::CodecReader<'_, $de, '_, '_>,
            ) -> ::core::result::Result<Self, $crate::codec::CodecError> {
                r.read_null()?;
                ::core::result::Result::Ok($Name)
            }
        });
    };

    (@emit_newtype_struct $Name:ident $ig:tt $dg:tt $ta:tt [$de:lifetime] $t0:ty) => {
        $crate::__impl_derive_json!(@emit_ser $ig $Name $ta {
            const MIN_JSON_BYTES: usize = <$t0 as $crate::codec::JsonSerialize>::MIN_JSON_BYTES;
            #[inline(always)]
            fn byte_hint(&self) -> usize {
                $crate::codec::JsonSerialize::byte_hint(&self.0)
            }
            #[inline(always)]
            fn json_serialize<const PRETTY: bool>(
                &self,
                w: &mut $crate::codec::CodecWriter<'_, PRETTY>,
            ) -> ::core::result::Result<(), $crate::codec::CodecError> {
                <$t0 as $crate::codec::JsonSerialize>::json_serialize(&self.0, w)
            }
        });
        $crate::__impl_derive_json!(@emit_de $dg [$de] $Name $ta {
            #[inline(always)]
            fn json_deserialize(
                r: $crate::codec::CodecReader<'_, $de, '_, '_>,
            ) -> ::core::result::Result<Self, $crate::codec::CodecError> {
                <$t0 as $crate::codec::JsonDeserialize<$de>>::json_deserialize(r).map($Name)
            }
        });
    };

    (@emit_tuple_struct $Name:ident $ig:tt $dg:tt $ta:tt [$de:lifetime] [ $($idx:tt : $ty:ty),+ ]) => {
        $crate::__impl_derive_json!(@emit_ser $ig $Name $ta {
            const MIN_JSON_BYTES: usize = <($($ty,)+) as $crate::codec::JsonSerialize>::MIN_JSON_BYTES;
            #[inline(always)]
            fn byte_hint(&self) -> usize {
                $crate::codec::JsonSerialize::byte_hint(&($(&self.$idx,)+))
            }
            #[inline(always)]
            fn json_serialize<const PRETTY: bool>(
                &self,
                w: &mut $crate::codec::CodecWriter<'_, PRETTY>,
            ) -> ::core::result::Result<(), $crate::codec::CodecError> {
                $crate::codec::JsonSerialize::json_serialize(&($(&self.$idx,)+), w)
            }
        });
        $crate::__impl_derive_json!(@emit_de $dg [$de] $Name $ta {
            #[inline(always)]
            fn json_deserialize(
                r: $crate::codec::CodecReader<'_, $de, '_, '_>,
            ) -> ::core::result::Result<Self, $crate::codec::CodecError> {
                let __tup = <($($ty,)+) as $crate::codec::JsonDeserialize<$de>>::json_deserialize(r)?;
                ::core::result::Result::Ok($Name($(__tup.$idx),+))
            }
        });
    };

    (@dispatch_tuple_elems [$(#[$smeta:meta])*] $svis:vis $Name:ident [$($dgen:tt)*] $ig:tt $dg:tt $ta:tt $delt:tt (
        $(#[$a0:meta])* $v0:vis $t0:ty $(,)?
    )) => {
        $(#[$smeta])*
        $svis struct $Name $($dgen)* ( $(#[$a0])* $v0 $t0 );
        $crate::__impl_derive_json!(@emit_newtype_struct $Name $ig $dg $ta $delt $t0);
    };
    (@dispatch_tuple_elems [$(#[$smeta:meta])*] $svis:vis $Name:ident [$($dgen:tt)*] $ig:tt $dg:tt $ta:tt $delt:tt (
        $(#[$a0:meta])* $v0:vis $t0:ty, $(#[$a1:meta])* $v1:vis $t1:ty $(,)?
    )) => {
        $(#[$smeta])*
        $svis struct $Name $($dgen)* ( $(#[$a0])* $v0 $t0, $(#[$a1])* $v1 $t1 );
        $crate::__impl_derive_json!(@emit_tuple_struct $Name $ig $dg $ta $delt [0: $t0, 1: $t1]);
    };
    (@dispatch_tuple_elems [$(#[$smeta:meta])*] $svis:vis $Name:ident [$($dgen:tt)*] $ig:tt $dg:tt $ta:tt $delt:tt (
        $(#[$a0:meta])* $v0:vis $t0:ty, $(#[$a1:meta])* $v1:vis $t1:ty, $(#[$a2:meta])* $v2:vis $t2:ty $(,)?
    )) => {
        $(#[$smeta])*
        $svis struct $Name $($dgen)* ( $(#[$a0])* $v0 $t0, $(#[$a1])* $v1 $t1, $(#[$a2])* $v2 $t2 );
        $crate::__impl_derive_json!(@emit_tuple_struct $Name $ig $dg $ta $delt [0: $t0, 1: $t1, 2: $t2]);
    };
    (@dispatch_tuple_elems [$(#[$smeta:meta])*] $svis:vis $Name:ident [$($dgen:tt)*] $ig:tt $dg:tt $ta:tt $delt:tt (
        $(#[$a0:meta])* $v0:vis $t0:ty, $(#[$a1:meta])* $v1:vis $t1:ty, $(#[$a2:meta])* $v2:vis $t2:ty, $(#[$a3:meta])* $v3:vis $t3:ty $(,)?
    )) => {
        $(#[$smeta])*
        $svis struct $Name $($dgen)* ( $(#[$a0])* $v0 $t0, $(#[$a1])* $v1 $t1, $(#[$a2])* $v2 $t2, $(#[$a3])* $v3 $t3 );
        $crate::__impl_derive_json!(@emit_tuple_struct $Name $ig $dg $ta $delt [0: $t0, 1: $t1, 2: $t2, 3: $t3]);
    };
    (@dispatch_tuple_elems [$(#[$smeta:meta])*] $svis:vis $Name:ident [$($dgen:tt)*] $ig:tt $dg:tt $ta:tt $delt:tt (
        $(#[$a0:meta])* $v0:vis $t0:ty, $(#[$a1:meta])* $v1:vis $t1:ty, $(#[$a2:meta])* $v2:vis $t2:ty, $(#[$a3:meta])* $v3:vis $t3:ty, $(#[$a4:meta])* $v4:vis $t4:ty $(,)?
    )) => {
        $(#[$smeta])*
        $svis struct $Name $($dgen)* ( $(#[$a0])* $v0 $t0, $(#[$a1])* $v1 $t1, $(#[$a2])* $v2 $t2, $(#[$a3])* $v3 $t3, $(#[$a4])* $v4 $t4 );
        $crate::__impl_derive_json!(@emit_tuple_struct $Name $ig $dg $ta $delt [0: $t0, 1: $t1, 2: $t2, 3: $t3, 4: $t4]);
    };
    (@dispatch_tuple_elems [$(#[$smeta:meta])*] $svis:vis $Name:ident [$($dgen:tt)*] $ig:tt $dg:tt $ta:tt $delt:tt (
        $(#[$a0:meta])* $v0:vis $t0:ty, $(#[$a1:meta])* $v1:vis $t1:ty, $(#[$a2:meta])* $v2:vis $t2:ty, $(#[$a3:meta])* $v3:vis $t3:ty, $(#[$a4:meta])* $v4:vis $t4:ty, $(#[$a5:meta])* $v5:vis $t5:ty $(,)?
    )) => {
        $(#[$smeta])*
        $svis struct $Name $($dgen)* ( $(#[$a0])* $v0 $t0, $(#[$a1])* $v1 $t1, $(#[$a2])* $v2 $t2, $(#[$a3])* $v3 $t3, $(#[$a4])* $v4 $t4, $(#[$a5])* $v5 $t5 );
        $crate::__impl_derive_json!(@emit_tuple_struct $Name $ig $dg $ta $delt [0: $t0, 1: $t1, 2: $t2, 3: $t3, 4: $t4, 5: $t5]);
    };

    // ── Enum variant `#[json(...)]` attribute TT-muncher (`rename`, `alias`) ──
    (@munch_var_jattr () -> ($mode:ident $hdr:tt $units:tt $payloads:tt $vattrs:tt $vwire:tt $vals:tt { $($rem:tt)* })) => {
        $crate::__impl_derive_json!(@munch_variants $mode $hdr $units $payloads $vattrs $vwire $vals { $($rem)* });
    };
    (@munch_var_jattr (, $($jr:tt)*) -> $st:tt) => {
        $crate::__impl_derive_json!(@munch_var_jattr ($($jr)*) -> $st);
    };
    (@munch_var_jattr (rename = $w:literal $($jr:tt)*) -> ($mode:ident $hdr:tt $units:tt $payloads:tt $vattrs:tt $old_w:tt $vals:tt $rem:tt)) => {
        $crate::__impl_derive_json!(@munch_var_jattr ($($jr)*) -> ($mode $hdr $units $payloads $vattrs [$w] $vals $rem));
    };
    (@munch_var_jattr (alias = $a:literal $($jr:tt)*) -> ($mode:ident $hdr:tt $units:tt $payloads:tt $vattrs:tt $vwire:tt [$($vals:tt)*] $rem:tt)) => {
        $crate::__impl_derive_json!(@munch_var_jattr ($($jr)*) -> ($mode $hdr $units $payloads $vattrs $vwire [$($vals)* [$a]] $rem));
    };

    // Finish parsing a struct variant's inner fields and resume `@munch_variants`:
    (@finish_fields (enum_struct_var $mode:ident $hdr:tt $units:tt [$($payloads:tt)*] $vattrs:tt $V:ident $vwire:tt $vals:tt { $($rem:tt)* }) [$hc:ident] $pfields:tt) => {
        $crate::__impl_derive_json!(@munch_variants $mode $hdr $units [
            $($payloads)*
            { kind: struct_v, attrs: $vattrs, name: $V, wire: $vwire, aliases: $vals, hc: [$hc], fields: $pfields }
        ] [] [] [] { $($rem)* });
    };

    // ── Enum variant list TT-muncher ──
    (@munch_variants $mode:ident $hdr:tt $units:tt $payloads:tt $vattrs:tt $vwire:tt $vals:tt {
        #[json($($j:tt)*)] $($rest:tt)*
    }) => {
        $crate::__impl_derive_json!(@munch_var_jattr ($($j)*) -> ($mode $hdr $units $payloads $vattrs $vwire $vals { $($rest)* }));
    };
    (@munch_variants $mode:ident $hdr:tt $units:tt $payloads:tt [$(#[$va:meta])*] $vwire:tt $vals:tt {
        #[$m:meta] $($rest:tt)*
    }) => {
        $crate::__impl_derive_json!(@munch_variants $mode $hdr $units $payloads [$(#[$va])* #[$m]] $vwire $vals { $($rest)* });
    };
    // Struct variant `Variant { ... }, rest...`
    (@munch_variants $mode:ident $hdr:tt $units:tt $payloads:tt $vattrs:tt [] $vals:tt {
        $V:ident { $($vf:tt)* } $(, $($rest:tt)*)?
    }) => {
        $crate::__impl_derive_json!(@munch_fields (enum_struct_var $mode $hdr $units $payloads $vattrs $V [::core::stringify!($V)] $vals { $($($rest)*)? }) [false] [] [] [] [] [trait] [always] { $($vf)* });
    };
    (@munch_variants $mode:ident $hdr:tt $units:tt $payloads:tt $vattrs:tt [$w:literal] $vals:tt {
        $V:ident { $($vf:tt)* } $(, $($rest:tt)*)?
    }) => {
        $crate::__impl_derive_json!(@munch_fields (enum_struct_var $mode $hdr $units $payloads $vattrs $V [$w] $vals { $($($rest)*)? }) [false] [] [] [] [] [trait] [always] { $($vf)* });
    };
    // Newtype variant `Variant(T0), rest...`
    (@munch_variants $mode:ident $hdr:tt $units:tt [$($payloads:tt)*] $vattrs:tt [] $vals:tt {
        $V:ident ( $t0:ty $(,)? ) $(, $($rest:tt)*)?
    }) => {
        $crate::__impl_derive_json!(@munch_variants $mode $hdr $units [
            $($payloads)*
            { kind: newtype_v, attrs: $vattrs, name: $V, wire: [::core::stringify!($V)], aliases: $vals, tys: [$t0] }
        ] [] [] [] { $($($rest)*)? });
    };
    (@munch_variants $mode:ident $hdr:tt $units:tt [$($payloads:tt)*] $vattrs:tt [$w:literal] $vals:tt {
        $V:ident ( $t0:ty $(,)? ) $(, $($rest:tt)*)?
    }) => {
        $crate::__impl_derive_json!(@munch_variants $mode $hdr $units [
            $($payloads)*
            { kind: newtype_v, attrs: $vattrs, name: $V, wire: [$w], aliases: $vals, tys: [$t0] }
        ] [] [] [] { $($($rest)*)? });
    };
    // Tuple variant `Variant(T0, T1, ...), rest...`
    (@munch_variants $mode:ident $hdr:tt $units:tt [$($payloads:tt)*] $vattrs:tt [] $vals:tt {
        $V:ident ( $t0:ty $(, $t:ty)+ $(,)? ) $(, $($rest:tt)*)?
    }) => {
        $crate::__impl_derive_json!(@munch_variants $mode $hdr $units [
            $($payloads)*
            { kind: tuple_v, attrs: $vattrs, name: $V, wire: [::core::stringify!($V)], aliases: $vals, tys: [$t0 $(, $t)+] }
        ] [] [] [] { $($($rest)*)? });
    };
    (@munch_variants $mode:ident $hdr:tt $units:tt [$($payloads:tt)*] $vattrs:tt [$w:literal] $vals:tt {
        $V:ident ( $t0:ty $(, $t:ty)+ $(,)? ) $(, $($rest:tt)*)?
    }) => {
        $crate::__impl_derive_json!(@munch_variants $mode $hdr $units [
            $($payloads)*
            { kind: tuple_v, attrs: $vattrs, name: $V, wire: [$w], aliases: $vals, tys: [$t0 $(, $t)+] }
        ] [] [] [] { $($($rest)*)? });
    };
    // Unit variant `Variant, rest...` or trailing `Variant`
    (@munch_variants $mode:ident $hdr:tt [$($units:tt)*] $payloads:tt $vattrs:tt [] $vals:tt {
        $V:ident , $($rest:tt)*
    }) => {
        $crate::__impl_derive_json!(@munch_variants $mode $hdr [
            $($units)*
            { attrs: $vattrs, name: $V, wire: [::core::stringify!($V)], aliases: $vals }
        ] $payloads [] [] [] { $($rest)* });
    };
    (@munch_variants $mode:ident $hdr:tt [$($units:tt)*] $payloads:tt $vattrs:tt [$w:literal] $vals:tt {
        $V:ident , $($rest:tt)*
    }) => {
        $crate::__impl_derive_json!(@munch_variants $mode $hdr [
            $($units)*
            { attrs: $vattrs, name: $V, wire: [$w], aliases: $vals }
        ] $payloads [] [] [] { $($rest)* });
    };
    (@munch_variants $mode:ident $hdr:tt [$($units:tt)*] $payloads:tt $vattrs:tt [] $vals:tt {
        $V:ident
    }) => {
        $crate::__impl_derive_json!(@finish_enum $mode $hdr [
            $($units)*
            { attrs: $vattrs, name: $V, wire: [::core::stringify!($V)], aliases: $vals }
        ] $payloads);
    };
    (@munch_variants $mode:ident $hdr:tt [$($units:tt)*] $payloads:tt $vattrs:tt [$w:literal] $vals:tt {
        $V:ident
    }) => {
        $crate::__impl_derive_json!(@finish_enum $mode $hdr [
            $($units)*
            { attrs: $vattrs, name: $V, wire: [$w], aliases: $vals }
        ] $payloads);
    };
    (@munch_variants $mode:ident $hdr:tt $units:tt $payloads:tt [] [] [] {}) => {
        $crate::__impl_derive_json!(@finish_enum $mode $hdr $units $payloads);
    };

    // ── Emit enum variant declarations ──
    // ── Emit enum declaration via item-position TT-muncher (no macro calls in variant position) ──
    (@emit_enum_raw ([$(#[$emeta:meta])*] $evis:vis $Name:ident [$($dgen:tt)*]) { $($body:tt)* }) => {
        $(#[$emeta])*
        $evis enum $Name $($dgen)* {
            $($body)*
        }
    };
    (@build_enum_item $decl_hdr:tt [ $($body:tt)* ] []) => {
        $crate::__impl_derive_json!(@emit_enum_raw $decl_hdr { $($body)* });
    };
    (@build_enum_item $decl_hdr:tt [ $($body:tt)* ] [
        { kind: newtype_v, attrs: [$(#[$va:meta])*], name: $V:ident, wire: $vw:tt, aliases: $va2:tt, tys: [$t0:ty] }
        $($rest:tt)*
    ]) => {
        $crate::__impl_derive_json!(@build_enum_item $decl_hdr [ $($body)* $(#[$va])* $V($t0), ] [ $($rest)* ]);
    };
    (@build_enum_item $decl_hdr:tt [ $($body:tt)* ] [
        { kind: tuple_v, attrs: [$(#[$va:meta])*], name: $V:ident, wire: $vw:tt, aliases: $va2:tt, tys: [$($t:ty),+] }
        $($rest:tt)*
    ]) => {
        $crate::__impl_derive_json!(@build_enum_item $decl_hdr [ $($body)* $(#[$va])* $V($($t),+), ] [ $($rest)* ]);
    };
    (@build_enum_item $decl_hdr:tt [ $($body:tt)* ] [
        { kind: struct_v, attrs: [$(#[$va:meta])*], name: $V:ident, wire: $vw:tt, aliases: $va2:tt, hc: $hc:tt, fields: [
            $({ attrs: [$(#[$fa:meta])*], vis: $fv:vis, name: $fnm:ident, ty: $fty:ty, wire: $fw:tt, aliases: $fal:tt, miss: $fms:tt, ser: $fsr:tt })*
        ] }
        $($rest:tt)*
    ]) => {
        $crate::__impl_derive_json!(@build_enum_item $decl_hdr [
            $($body)*
            $(#[$va])* $V { $($(#[$fa])* $fnm : $fty,)* },
        ] [ $($rest)* ]);
    };

    // ── Externally tagged enum `match` builders (no macro calls in match-arm position) ──
    (@ser_ext_match $self_v:ident $Name:ident $w:ident [ $($arms:tt)* ] []) => {
        match $self_v {
            $($arms)*
        }
    };
    (@ser_ext_match $self_v:ident $Name:ident $w:ident [ $($arms:tt)* ] [
        { kind: newtype_v, attrs: $va:tt, name: $V:ident, wire: [$($vw:tt)+], aliases: $al:tt, tys: [$t0:ty] }
        $($rest:tt)*
    ]) => {
        $crate::__impl_derive_json!(@ser_ext_match $self_v $Name $w [
            $($arms)*
            $Name::$V(__v0) => {
                $w.__struct_field_first(
                    ::core::concat!("{\"", $($vw)+, "\":").as_bytes(),
                    ::core::concat!("\"", $($vw)+, "\": ").as_bytes(),
                );
                <$t0 as $crate::codec::JsonSerialize>::json_serialize(__v0, $w)?;
                $w.__struct_end();
            }
        ] [ $($rest)* ])
    };
    (@ser_ext_match $self_v:ident $Name:ident $w:ident [ $($arms:tt)* ] [
        { kind: tuple_v, attrs: $va:tt, name: $V:ident, wire: [$($vw:tt)+], aliases: $al:tt, tys: [$t0:ty, $t1:ty] }
        $($rest:tt)*
    ]) => {
        $crate::__impl_derive_json!(@ser_ext_match $self_v $Name $w [
            $($arms)*
            $Name::$V(__v0, __v1) => {
                $w.__struct_field_first(::core::concat!("{\"", $($vw)+, "\":").as_bytes(), ::core::concat!("\"", $($vw)+, "\": ").as_bytes());
                $crate::codec::JsonSerialize::json_serialize(&(__v0, __v1), $w)?;
                $w.__struct_end();
            }
        ] [ $($rest)* ])
    };
    (@ser_ext_match $self_v:ident $Name:ident $w:ident [ $($arms:tt)* ] [
        { kind: tuple_v, attrs: $va:tt, name: $V:ident, wire: [$($vw:tt)+], aliases: $al:tt, tys: [$t0:ty, $t1:ty, $t2:ty] }
        $($rest:tt)*
    ]) => {
        $crate::__impl_derive_json!(@ser_ext_match $self_v $Name $w [
            $($arms)*
            $Name::$V(__v0, __v1, __v2) => {
                $w.__struct_field_first(::core::concat!("{\"", $($vw)+, "\":").as_bytes(), ::core::concat!("\"", $($vw)+, "\": ").as_bytes());
                $crate::codec::JsonSerialize::json_serialize(&(__v0, __v1, __v2), $w)?;
                $w.__struct_end();
            }
        ] [ $($rest)* ])
    };
    (@ser_ext_match $self_v:ident $Name:ident $w:ident [ $($arms:tt)* ] [
        { kind: tuple_v, attrs: $va:tt, name: $V:ident, wire: [$($vw:tt)+], aliases: $al:tt, tys: [$t0:ty, $t1:ty, $t2:ty, $t3:ty] }
        $($rest:tt)*
    ]) => {
        $crate::__impl_derive_json!(@ser_ext_match $self_v $Name $w [
            $($arms)*
            $Name::$V(__v0, __v1, __v2, __v3) => {
                $w.__struct_field_first(::core::concat!("{\"", $($vw)+, "\":").as_bytes(), ::core::concat!("\"", $($vw)+, "\": ").as_bytes());
                $crate::codec::JsonSerialize::json_serialize(&(__v0, __v1, __v2, __v3), $w)?;
                $w.__struct_end();
            }
        ] [ $($rest)* ])
    };
    (@ser_ext_match $self_v:ident $Name:ident $w:ident [ $($arms:tt)* ] [
        { kind: tuple_v, attrs: $va:tt, name: $V:ident, wire: [$($vw:tt)+], aliases: $al:tt, tys: [$t0:ty, $t1:ty, $t2:ty, $t3:ty, $t4:ty] }
        $($rest:tt)*
    ]) => {
        $crate::__impl_derive_json!(@ser_ext_match $self_v $Name $w [
            $($arms)*
            $Name::$V(__v0, __v1, __v2, __v3, __v4) => {
                $w.__struct_field_first(::core::concat!("{\"", $($vw)+, "\":").as_bytes(), ::core::concat!("\"", $($vw)+, "\": ").as_bytes());
                $crate::codec::JsonSerialize::json_serialize(&(__v0, __v1, __v2, __v3, __v4), $w)?;
                $w.__struct_end();
            }
        ] [ $($rest)* ])
    };
    (@ser_ext_match $self_v:ident $Name:ident $w:ident [ $($arms:tt)* ] [
        { kind: tuple_v, attrs: $va:tt, name: $V:ident, wire: [$($vw:tt)+], aliases: $al:tt, tys: [$t0:ty, $t1:ty, $t2:ty, $t3:ty, $t4:ty, $t5:ty] }
        $($rest:tt)*
    ]) => {
        $crate::__impl_derive_json!(@ser_ext_match $self_v $Name $w [
            $($arms)*
            $Name::$V(__v0, __v1, __v2, __v3, __v4, __v5) => {
                $w.__struct_field_first(::core::concat!("{\"", $($vw)+, "\":").as_bytes(), ::core::concat!("\"", $($vw)+, "\": ").as_bytes());
                $crate::codec::JsonSerialize::json_serialize(&(__v0, __v1, __v2, __v3, __v4, __v5), $w)?;
                $w.__struct_end();
            }
        ] [ $($rest)* ])
    };
    (@ser_ext_match $self_v:ident $Name:ident $w:ident [ $($arms:tt)* ] [
        { kind: struct_v, attrs: $va:tt, name: $V:ident, wire: [$($vw:tt)+], aliases: $al:tt, hc: $hc:tt, fields: [
            $({ attrs: $fa:tt, vis: $fv:vis, name: $fnm:ident, ty: $fty:ty, wire: [$($fw:tt)+], aliases: $fal:tt, miss: $fms:tt, ser: $fsr:tt })*
        ] }
        $($rest:tt)*
    ]) => {
        $crate::__impl_derive_json!(@ser_ext_match $self_v $Name $w [
            $($arms)*
            $Name::$V { $($fnm),* } => {
                $w.__struct_field_first(
                    ::core::concat!("{\"", $($vw)+, "\":").as_bytes(),
                    ::core::concat!("\"", $($vw)+, "\": ").as_bytes(),
                );
                let mut __wrote = false;
                $(
                    $crate::__impl_derive_json!(@ser_cond_field $fsr $fnm, [$($fw)+], $w, __wrote);
                )*
                if __wrote {
                    $w.__struct_end();
                } else {
                    $w.__struct_empty();
                }
                $w.__struct_end();
            }
        ] [ $($rest)* ])
    };

    (@de_ext_payload [$de:lifetime] $Name:ident $vv:ident $scratch:ident { kind: newtype_v, attrs: $va:tt, name: $V:ident, wire: [$($vw:tt)+], aliases: $al:tt, tys: [$t0:ty] }) => {{
        let __val = <$t0 as $crate::codec::JsonDeserialize<$de>>::json_deserialize($vv.__with_scratch(&mut *$scratch))
            .map_err(|__e| __e.with_field($($vw)+))?;
        $Name::$V(__val)
    }};
    (@de_ext_payload [$de:lifetime] $Name:ident $vv:ident $scratch:ident { kind: tuple_v, attrs: $va:tt, name: $V:ident, wire: [$($vw:tt)+], aliases: $al:tt, tys: [$t0:ty, $t1:ty] }) => {{
        let __t = <($t0, $t1) as $crate::codec::JsonDeserialize<$de>>::json_deserialize($vv.__with_scratch(&mut *$scratch))
            .map_err(|__e| __e.with_field($($vw)+))?;
        $Name::$V(__t.0, __t.1)
    }};
    (@de_ext_payload [$de:lifetime] $Name:ident $vv:ident $scratch:ident { kind: tuple_v, attrs: $va:tt, name: $V:ident, wire: [$($vw:tt)+], aliases: $al:tt, tys: [$t0:ty, $t1:ty, $t2:ty] }) => {{
        let __t = <($t0, $t1, $t2) as $crate::codec::JsonDeserialize<$de>>::json_deserialize($vv.__with_scratch(&mut *$scratch))
            .map_err(|__e| __e.with_field($($vw)+))?;
        $Name::$V(__t.0, __t.1, __t.2)
    }};
    (@de_ext_payload [$de:lifetime] $Name:ident $vv:ident $scratch:ident { kind: tuple_v, attrs: $va:tt, name: $V:ident, wire: [$($vw:tt)+], aliases: $al:tt, tys: [$t0:ty, $t1:ty, $t2:ty, $t3:ty] }) => {{
        let __t = <($t0, $t1, $t2, $t3) as $crate::codec::JsonDeserialize<$de>>::json_deserialize($vv.__with_scratch(&mut *$scratch))
            .map_err(|__e| __e.with_field($($vw)+))?;
        $Name::$V(__t.0, __t.1, __t.2, __t.3)
    }};
    (@de_ext_payload [$de:lifetime] $Name:ident $vv:ident $scratch:ident { kind: tuple_v, attrs: $va:tt, name: $V:ident, wire: [$($vw:tt)+], aliases: $al:tt, tys: [$t0:ty, $t1:ty, $t2:ty, $t3:ty, $t4:ty] }) => {{
        let __t = <($t0, $t1, $t2, $t3, $t4) as $crate::codec::JsonDeserialize<$de>>::json_deserialize($vv.__with_scratch(&mut *$scratch))
            .map_err(|__e| __e.with_field($($vw)+))?;
        $Name::$V(__t.0, __t.1, __t.2, __t.3, __t.4)
    }};
    (@de_ext_payload [$de:lifetime] $Name:ident $vv:ident $scratch:ident { kind: tuple_v, attrs: $va:tt, name: $V:ident, wire: [$($vw:tt)+], aliases: $al:tt, tys: [$t0:ty, $t1:ty, $t2:ty, $t3:ty, $t4:ty, $t5:ty] }) => {{
        let __t = <($t0, $t1, $t2, $t3, $t4, $t5) as $crate::codec::JsonDeserialize<$de>>::json_deserialize($vv.__with_scratch(&mut *$scratch))
            .map_err(|__e| __e.with_field($($vw)+))?;
        $Name::$V(__t.0, __t.1, __t.2, __t.3, __t.4, __t.5)
    }};
    (@de_ext_payload [$de:lifetime] $Name:ident $vv:ident $scratch:ident { kind: struct_v, attrs: $va:tt, name: $V:ident, wire: [$($vw:tt)+], aliases: $al:tt, hc: $hc:tt, fields: [
        $({ attrs: $fa:tt, vis: $fv:vis, name: $fnm:ident, ty: $fty:ty, wire: [$($fw:tt)+], aliases: [$([$($fal:tt)+])*], miss: $fms:tt, ser: $fsr:tt })*
    ] }) => {{
        let __vname: &'static str = $($vw)+;
        let (mut __inner, __iscr) = $vv
            .__with_scratch(&mut *$scratch)
            .__begin_object()
            .map_err(|__e| __e.with_field(__vname))?;
        $(let mut $fnm: ::core::option::Option<$fty> = ::core::option::Option::None;)*
        let mut __ikb = $crate::codec::__new_vec();
        while let ::core::option::Option::Some((__ik, __iv)) = __inner
            .__next_field(&mut __ikb)
            .map_err(|__e| __e.with_field(__vname))?
        {
            match __ik {
                $(
                    $($fw)+ $(| $($fal)+)* => {
                        $crate::__impl_derive_json!(@de_slot_action [$de] $fsr $fnm : $fty, [$($fw)+], __iv, __iscr);
                    }
                )*
                _ => __iv.skip(),
            }
        }
        $Name::$V {
            $(
                $fnm: $crate::__impl_derive_json!(@de_resolve_missing_res [$de] $fms $fnm : $fty, [$($fw)+])
                    .map_err(|__e| __e.with_field(__vname))?,
            )*
        }
    }};

    (@de_ext_match [$de:lifetime] $Name:ident $vk:ident $vv:ident $scratch:ident $odoc:ident $opos:ident [ $($arms:tt)* ] []) => {
        match $vk {
            $($arms)*
            __other => {
                ::core::mem::drop($vv);
                ::core::result::Result::<Self, $crate::codec::CodecError>::Err(
                    $crate::codec::CodecTaggedObject::__unknown_err($odoc, $opos, __other),
                )
            }
        }
    };
    (@de_ext_match [$de:lifetime] $Name:ident $vk:ident $vv:ident $scratch:ident $odoc:ident $opos:ident [ $($arms:tt)* ] [
        { kind: $k:ident, attrs: $va:tt, name: $V:ident, wire: [$($vw:tt)+], aliases: [$([$($val:tt)+])*], $($vbody:tt)* }
        $($rest:tt)*
    ]) => {
        $crate::__impl_derive_json!(@de_ext_match [$de] $Name $vk $vv $scratch $odoc $opos [
            $($arms)*
            $($vw)+ $(| $($val)+)* => ::core::result::Result::Ok(
                $crate::__impl_derive_json!(@de_ext_payload [$de] $Name $vv $scratch {
                    kind: $k, attrs: $va, name: $V, wire: [$($vw)+], aliases: [$([$($val)+])*], $($vbody)*
                })
            ),
        ] [ $($rest)* ])
    };

    // ── Externally tagged enum emission ──
    (@finish_enum ext ($decl_hdr:tt $Name:ident $ig:tt $dg:tt $ta:tt [$de:lifetime]) [
        $({ attrs: [$(#[$uva:meta])*], name: $UV:ident, wire: [$($uw:tt)+], aliases: [$([$($ual:tt)+])*] })*
    ] [ $($pvars:tt)* ]) => {
        $crate::__impl_derive_json!(@build_enum_item $decl_hdr [
            $($(#[$uva])* $UV,)*
        ] [ $($pvars)* ]);

        $crate::__impl_derive_json!(@emit_ser $ig $Name $ta {
            const MIN_JSON_BYTES: usize = 2;
            #[inline]
            fn json_serialize<const PRETTY: bool>(
                &self,
                w: &mut $crate::codec::CodecWriter<'_, PRETTY>,
            ) -> ::core::result::Result<(), $crate::codec::CodecError> {
                $crate::__impl_derive_json!(@ser_ext_match self $Name w [
                    $(
                        $Name::$UV => {
                            w.write_raw_json(::core::concat!("\"", $($uw)+, "\""));
                        }
                    )*
                ] [ $($pvars)* ]);
                ::core::result::Result::Ok(())
            }
        });

        $crate::__impl_derive_json!(@emit_de $dg [$de] $Name $ta {
            #[inline]
            #[allow(non_snake_case, unused_mut)]
            fn json_deserialize(
                r: $crate::codec::CodecReader<'_, $de, '_, '_>,
            ) -> ::core::result::Result<Self, $crate::codec::CodecError> {
                match r.peek_byte()? {
                    b'"' => {
                        let __err_ref = r.__pos_err("unknown enum variant");
                        let __s = r.read_cow_str()?;
                        match __s.as_ref() {
                            $(
                                $($uw)+ $(| $($ual)+)* => ::core::result::Result::Ok($Name::$UV),
                            )*
                            _ => ::core::result::Result::Err(__err_ref),
                        }
                    }
                    b'{' => {
                        let (mut __outer, __scratch) = r.__begin_object()?;
                        let (__odoc, __opos) = __outer.__doc_and_pos();
                        let mut __kb = $crate::codec::__new_vec();
                        let ::core::option::Option::Some((__vk, __vv)) = __outer.__next_field(&mut __kb)? else {
                            return ::core::result::Result::Err(__outer.__pos_err("expected non-empty enum variant object"));
                        };
                        let __res = ($crate::__impl_derive_json!(
                            @de_ext_match [$de] $Name __vk __vv __scratch __odoc __opos [] [ $($pvars)* ]
                        ))?;
                        if !__outer.__try_close() {
                            let __extra_err =
                                __outer.__pos_err("expected single-key enum variant object");
                            if let ::core::option::Option::Some((_, __extra)) =
                                __outer.__next_field(&mut __kb)?
                            {
                                __extra.skip();
                                return ::core::result::Result::Err(__extra_err);
                            }
                        }
                        ::core::result::Result::Ok(__res)
                    }
                    _ => ::core::result::Result::Err(
                        r.__pos_err("expected JSON string or single-key enum variant object"),
                    ),
                }
            }
        });
    };

    // ── Internally tagged enum (`#[json(tag = "...")]`) helpers & emission ──
    (@ser_tag_match $self_v:ident $tag:literal $Name:ident $w:ident [ $($arms:tt)* ] []) => {
        match $self_v {
            $($arms)*
        }
    };
    (@ser_tag_match $self_v:ident $tag:literal $Name:ident $w:ident [ $($arms:tt)* ] [
        { kind: struct_v, attrs: $va:tt, name: $V:ident, wire: [$($vw:tt)+], aliases: $al:tt, hc: $hc:tt, fields: [
            $({ attrs: $fa:tt, vis: $fv:vis, name: $fnm:ident, ty: $fty:ty, wire: [$($fw:tt)+], aliases: $fal:tt, miss: $fms:tt, ser: $fsr:tt })*
        ] }
        $($rest:tt)*
    ]) => {
        $crate::__impl_derive_json!(@ser_tag_match $self_v $tag $Name $w [
            $($arms)*
            $Name::$V { $($fnm),* } => {
                $w.__struct_field_first(
                    ::core::concat!("{\"", $tag, "\":").as_bytes(),
                    ::core::concat!("\"", $tag, "\": ").as_bytes(),
                );
                $w.write_raw_json(::core::concat!("\"", $($vw)+, "\""));
                $(
                    $crate::__impl_derive_json!(@ser_after_tag $fsr $fnm, [$($fw)+], $w);
                )*
                $w.__struct_end();
            }
        ] [ $($rest)* ])
    };

    (@de_tag_struct_body [$de:lifetime] $tag:literal $Name:ident $V:ident $tagged:ident $scratch:ident [
        $({ attrs: $fa:tt, vis: $fv:vis, name: $fnm:ident, ty: $fty:ty, wire: [$($fw:tt)+], aliases: [$([$($fal:tt)+])*], miss: $fms:tt, ser: $fsr:tt })*
    ]) => {{
        $(let mut $fnm: ::core::option::Option<$fty> = ::core::option::Option::None;)*
        match $tagged {
            $crate::codec::CodecTaggedObject::First(mut __obj) => {
                let mut __kb = $crate::codec::__new_vec();
                while let ::core::option::Option::Some((__k, __v)) = __obj.__next_field(&mut __kb)? {
                    match __k {
                        $(
                            $($fw)+ $(| $($fal)+)* => {
                                $crate::__impl_derive_json!(@de_slot_action [$de] $fsr $fnm : $fty, [$($fw)+], __v, $scratch);
                            }
                        )*
                        _ => __v.skip(),
                    }
                }
            }
            $crate::codec::CodecTaggedObject::Rewind(mut __od) => {
                let mut __obj = $crate::codec::CodecObjectCursor::__from_ondemand(&mut __od)?;
                let mut __kb = $crate::codec::__new_vec();
                while let ::core::option::Option::Some((__k, __v)) = __obj.__next_field(&mut __kb)? {
                    if __k == $tag {
                        __v.skip();
                        continue;
                    }
                    match __k {
                        $(
                            $($fw)+ $(| $($fal)+)* => {
                                $crate::__impl_derive_json!(@de_slot_action [$de] $fsr $fnm : $fty, [$($fw)+], __v, $scratch);
                            }
                        )*
                        _ => __v.skip(),
                    }
                }
            }
        }
        $Name::$V {
            $(
                $fnm: $crate::__impl_derive_json!(@de_resolve_missing_res [$de] $fms $fnm : $fty, [$($fw)+])?,
            )*
        }
    }};

    (@de_tag_match [$de:lifetime] $tag:literal $Name:ident $tag_val:ident $tagged:ident $scratch:ident $doc:ident $obj_pos:ident [ $($arms:tt)* ] []) => {
        match $tag_val.as_ref() {
            $($arms)*
            __other => ::core::result::Result::<Self, $crate::codec::CodecError>::Err(
                $crate::codec::CodecTaggedObject::__unknown_err($doc, $obj_pos, __other),
            ),
        }
    };
    (@de_tag_match [$de:lifetime] $tag:literal $Name:ident $tag_val:ident $tagged:ident $scratch:ident $doc:ident $obj_pos:ident [ $($arms:tt)* ] [
        { kind: struct_v, attrs: $va:tt, name: $V:ident, wire: [$($vw:tt)+], aliases: [$([$($val:tt)+])*], hc: $hc:tt, fields: $pfields:tt }
        $($rest:tt)*
    ]) => {
        $crate::__impl_derive_json!(@de_tag_match [$de] $tag $Name $tag_val $tagged $scratch $doc $obj_pos [
            $($arms)*
            $($vw)+ $(| $($val)+)* => ::core::result::Result::Ok(
                $crate::__impl_derive_json!(@de_tag_struct_body [$de] $tag $Name $V $tagged $scratch $pfields)
            ),
        ] [ $($rest)* ])
    };

    (@finish_enum tag (($tag:literal) $decl_hdr:tt $Name:ident $ig:tt $dg:tt $ta:tt [$de:lifetime]) [
        $({ attrs: [$(#[$uva:meta])*], name: $UV:ident, wire: [$($uw:tt)+], aliases: [$([$($ual:tt)+])*] })*
    ] [ $($pvars:tt)* ]) => {
        $crate::__impl_derive_json!(@build_enum_item $decl_hdr [
            $($(#[$uva])* $UV,)*
        ] [ $($pvars)* ]);

        $crate::__impl_derive_json!(@emit_ser $ig $Name $ta {
            const MIN_JSON_BYTES: usize = 6 + $tag.len();
            #[inline]
            fn json_serialize<const PRETTY: bool>(
                &self,
                w: &mut $crate::codec::CodecWriter<'_, PRETTY>,
            ) -> ::core::result::Result<(), $crate::codec::CodecError> {
                $crate::__impl_derive_json!(@ser_tag_match self $tag $Name w [
                    $(
                        $Name::$UV => {
                            if !PRETTY {
                                w.write_raw_json(::core::concat!("{\"", $tag, "\":\"", $($uw)+, "\"}"));
                            } else {
                                w.__struct_field_first(
                                    ::core::concat!("{\"", $tag, "\":").as_bytes(),
                                    ::core::concat!("\"", $tag, "\": ").as_bytes(),
                                );
                                w.write_raw_json(::core::concat!("\"", $($uw)+, "\""));
                                w.__struct_end();
                            }
                        }
                    )*
                ] [ $($pvars)* ]);
                ::core::result::Result::Ok(())
            }
        });

        $crate::__impl_derive_json!(@emit_de $dg [$de] $Name $ta {
            #[inline]
            #[allow(non_snake_case, unused_mut)]
            fn json_deserialize(
                r: $crate::codec::CodecReader<'_, $de, '_, '_>,
            ) -> ::core::result::Result<Self, $crate::codec::CodecError> {
                let (__tag_val, __tagged, __scratch, __obj_pos, __doc) =
                    r.__begin_tagged_object(::core::concat!("\"", $tag, "\":").as_bytes(), $tag)?;
                $crate::__impl_derive_json!(@de_tag_match [$de] $tag $Name __tag_val __tagged __scratch __doc __obj_pos [
                    $(
                        $($uw)+ $(| $($ual)+)* => {
                            if let $crate::codec::CodecTaggedObject::First(mut __obj) = __tagged
                                && !__obj.__try_close()
                            {
                                let mut __kb = $crate::codec::__new_vec();
                                while let ::core::option::Option::Some((_, __v)) = __obj.__next_field(&mut __kb)? {
                                    __v.skip();
                                }
                            }
                            ::core::result::Result::Ok($Name::$UV)
                        }
                    )*
                ] [ $($pvars)* ])
            }
        });
    };

    // ── Outer item attribute collection (`#[json(tag = "...")]` vs regular Rust attributes) ──
    (@item_attrs [$(#[$kept:meta])*] $tag_opt:tt #[json(tag = $tag:literal)] $($rest:tt)*) => {
        $crate::__impl_derive_json!(@item_attrs [$(#[$kept])*] [Some($tag)] $($rest)*);
    };
    (@item_attrs [$(#[$kept:meta])*] $tag_opt:tt #[$m:meta] $($rest:tt)*) => {
        $crate::__impl_derive_json!(@item_attrs [$(#[$kept])* #[$m]] $tag_opt $($rest)*);
    };
    (@item_attrs $kept:tt [None] $vis:vis struct $($rest:tt)*) => {
        $crate::__impl_derive_json!(@dispatch_struct $kept $vis $($rest)*);
    };
    (@item_attrs $kept:tt $tag_opt:tt $vis:vis enum $($rest:tt)*) => {
        $crate::__impl_derive_json!(@dispatch_enum $kept $tag_opt $vis $($rest)*);
    };

    // ── Struct header & body shape dispatch ──
    // Named-field structs:
    (@dispatch_struct $kept:tt $vis:vis $Name:ident < $lt:lifetime $(, $T:ident)+ > { $($fields:tt)* } $($tail:tt)*) => {
        $crate::__impl_derive_json!(@munch_fields
            (struct_def $kept $vis $Name [<$lt $(, $T)+>] [$lt $(, $T : $crate::codec::JsonSerialize)+] [$lt $(, $T : $crate::codec::JsonDeserialize<$lt>)+] [<$lt $(, $T)+>] [$lt])
            [false] [] [] [] [] [trait] [always] { $($fields)* }
        );
        $crate::derive_json!($($tail)*);
    };
    (@dispatch_struct $kept:tt $vis:vis $Name:ident < $lt:lifetime > { $($fields:tt)* } $($tail:tt)*) => {
        $crate::__impl_derive_json!(@munch_fields
            (struct_def $kept $vis $Name [<$lt>] [$lt] [$lt] [<$lt>] [$lt])
            [false] [] [] [] [] [trait] [always] { $($fields)* }
        );
        $crate::derive_json!($($tail)*);
    };
    (@dispatch_struct $kept:tt $vis:vis $Name:ident < $($T:ident),+ > { $($fields:tt)* } $($tail:tt)*) => {
        $crate::__impl_derive_json!(@munch_fields
            (struct_def $kept $vis $Name [<$($T),+>] [$($T : $crate::codec::JsonSerialize),+] ['__de $(, $T : $crate::codec::JsonDeserialize<'__de>)+] [<$($T),+>] ['__de])
            [false] [] [] [] [] [trait] [always] { $($fields)* }
        );
        $crate::derive_json!($($tail)*);
    };
    (@dispatch_struct $kept:tt $vis:vis $Name:ident { $($fields:tt)* } $($tail:tt)*) => {
        $crate::__impl_derive_json!(@munch_fields
            (struct_def $kept $vis $Name [] [] ['__de] [] ['__de])
            [false] [] [] [] [] [trait] [always] { $($fields)* }
        );
        $crate::derive_json!($($tail)*);
    };

    // Newtype & tuple structs:
    (@dispatch_struct $kept:tt $vis:vis $Name:ident < $lt:lifetime $(, $T:ident)+ > ( $($elems:tt)+ ) ; $($tail:tt)*) => {
        $crate::__impl_derive_json!(@dispatch_tuple_elems
            $kept $vis $Name [<$lt $(, $T)+>] [$lt $(, $T : $crate::codec::JsonSerialize)+] [$lt $(, $T : $crate::codec::JsonDeserialize<$lt>)+] [<$lt $(, $T)+>] [$lt] ($($elems)+)
        );
        $crate::derive_json!($($tail)*);
    };
    (@dispatch_struct $kept:tt $vis:vis $Name:ident < $lt:lifetime > ( $($elems:tt)+ ) ; $($tail:tt)*) => {
        $crate::__impl_derive_json!(@dispatch_tuple_elems
            $kept $vis $Name [<$lt>] [$lt] [$lt] [<$lt>] [$lt] ($($elems)+)
        );
        $crate::derive_json!($($tail)*);
    };
    (@dispatch_struct $kept:tt $vis:vis $Name:ident < $($T:ident),+ > ( $($elems:tt)+ ) ; $($tail:tt)*) => {
        $crate::__impl_derive_json!(@dispatch_tuple_elems
            $kept $vis $Name [<$($T),+>] [$($T : $crate::codec::JsonSerialize),+] ['__de $(, $T : $crate::codec::JsonDeserialize<'__de>)+] [<$($T),+>] ['__de] ($($elems)+)
        );
        $crate::derive_json!($($tail)*);
    };
    (@dispatch_struct $kept:tt $vis:vis $Name:ident ( $($elems:tt)+ ) ; $($tail:tt)*) => {
        $crate::__impl_derive_json!(@dispatch_tuple_elems
            $kept $vis $Name [] [] ['__de] [] ['__de] ($($elems)+)
        );
        $crate::derive_json!($($tail)*);
    };

    // Unit structs:
    (@dispatch_struct [$(#[$smeta:meta])*] $vis:vis $Name:ident ; $($tail:tt)*) => {
        $(#[$smeta])*
        $vis struct $Name;
        $crate::__impl_derive_json!(@emit_unit_struct $Name [] ['__de] [] ['__de]);
        $crate::derive_json!($($tail)*);
    };

    // ── Enum header dispatch (externally tagged & internally tagged `#[json(tag = "...")]`) ──
    (@dispatch_enum $kept:tt [None] $vis:vis $Name:ident < $lt:lifetime $(, $T:ident)+ > { $($vars:tt)* } $($tail:tt)*) => {
        $crate::__impl_derive_json!(@munch_variants ext
            (($kept $vis $Name [<$lt $(, $T)+>]) $Name [$lt $(, $T : $crate::codec::JsonSerialize)+] [$lt $(, $T : $crate::codec::JsonDeserialize<$lt>)+] [<$lt $(, $T)+>] [$lt])
            [] [] [] [] [] { $($vars)* }
        );
        $crate::derive_json!($($tail)*);
    };
    (@dispatch_enum $kept:tt [None] $vis:vis $Name:ident < $lt:lifetime > { $($vars:tt)* } $($tail:tt)*) => {
        $crate::__impl_derive_json!(@munch_variants ext
            (($kept $vis $Name [<$lt>]) $Name [$lt] [$lt] [<$lt>] [$lt])
            [] [] [] [] [] { $($vars)* }
        );
        $crate::derive_json!($($tail)*);
    };
    (@dispatch_enum $kept:tt [None] $vis:vis $Name:ident < $($T:ident),+ > { $($vars:tt)* } $($tail:tt)*) => {
        $crate::__impl_derive_json!(@munch_variants ext
            (($kept $vis $Name [<$($T),+>]) $Name [$($T : $crate::codec::JsonSerialize),+] ['__de $(, $T : $crate::codec::JsonDeserialize<'__de>)+] [<$($T),+>] ['__de])
            [] [] [] [] [] { $($vars)* }
        );
        $crate::derive_json!($($tail)*);
    };
    (@dispatch_enum $kept:tt [None] $vis:vis $Name:ident { $($vars:tt)* } $($tail:tt)*) => {
        $crate::__impl_derive_json!(@munch_variants ext
            (($kept $vis $Name []) $Name [] ['__de] [] ['__de])
            [] [] [] [] [] { $($vars)* }
        );
        $crate::derive_json!($($tail)*);
    };

    (@dispatch_enum $kept:tt [Some($tag:literal)] $vis:vis $Name:ident < $lt:lifetime $(, $T:ident)+ > { $($vars:tt)* } $($tail:tt)*) => {
        $crate::__impl_derive_json!(@munch_variants tag
            (($tag) ($kept $vis $Name [<$lt $(, $T)+>]) $Name [$lt $(, $T : $crate::codec::JsonSerialize)+] [$lt $(, $T : $crate::codec::JsonDeserialize<$lt>)+] [<$lt $(, $T)+>] [$lt])
            [] [] [] [] [] { $($vars)* }
        );
        $crate::derive_json!($($tail)*);
    };
    (@dispatch_enum $kept:tt [Some($tag:literal)] $vis:vis $Name:ident < $lt:lifetime > { $($vars:tt)* } $($tail:tt)*) => {
        $crate::__impl_derive_json!(@munch_variants tag
            (($tag) ($kept $vis $Name [<$lt>]) $Name [$lt] [$lt] [<$lt>] [$lt])
            [] [] [] [] [] { $($vars)* }
        );
        $crate::derive_json!($($tail)*);
    };
    (@dispatch_enum $kept:tt [Some($tag:literal)] $vis:vis $Name:ident < $($T:ident),+ > { $($vars:tt)* } $($tail:tt)*) => {
        $crate::__impl_derive_json!(@munch_variants tag
            (($tag) ($kept $vis $Name [<$($T),+>]) $Name [$($T : $crate::codec::JsonSerialize),+] ['__de $(, $T : $crate::codec::JsonDeserialize<'__de>)+] [<$($T),+>] ['__de])
            [] [] [] [] [] { $($vars)* }
        );
        $crate::derive_json!($($tail)*);
    };
    (@dispatch_enum $kept:tt [Some($tag:literal)] $vis:vis $Name:ident { $($vars:tt)* } $($tail:tt)*) => {
        $crate::__impl_derive_json!(@munch_variants tag
            (($tag) ($kept $vis $Name []) $Name [] ['__de] [] ['__de])
            [] [] [] [] [] { $($vars)* }
        );
        $crate::derive_json!($($tail)*);
    };
}

/// Declarative macro generating [`JsonSerialize`] and [`JsonDeserialize`] implementations
/// for structs (named, newtype, tuple, unit, generic, or zero-copy `<'a>`), enums (unit,
/// externally tagged, or internally tagged via `#[json(tag = "...")]`), field attributes
/// (`rename`, `alias`, `default`, `skip_serializing_if_none`, `skip_serializing_if`, `skip`),
/// and pre-declared structs via `impl`.
#[macro_export]
macro_rules! derive_json {
    () => {};
    (
        impl <$lt:lifetime $(, $T:ident)+> $Name:ident <$lt2:lifetime $(, $T2:ident)+> {
            $($fields:tt)*
        }
        $($rest:tt)*
    ) => {
        $crate::__impl_derive_json!(@munch_fields
            (struct_impl_only $Name [$lt $(, $T : $crate::codec::JsonSerialize)+] [$lt $(, $T : $crate::codec::JsonDeserialize<$lt>)+] [<$lt $(, $T)+>] [$lt])
            [false] [] [] [] [] [trait] [always] { $($fields)* }
        );
        $crate::derive_json!($($rest)*);
    };
    (
        impl <$lt:lifetime> $Name:ident <$lt2:lifetime> {
            $($fields:tt)*
        }
        $($rest:tt)*
    ) => {
        $crate::__impl_derive_json!(@munch_fields
            (struct_impl_only $Name [$lt] [$lt] [<$lt>] [$lt])
            [false] [] [] [] [] [trait] [always] { $($fields)* }
        );
        $crate::derive_json!($($rest)*);
    };
    (
        impl <$($T:ident),+> $Name:ident <$($T2:ident),+> {
            $($fields:tt)*
        }
        $($rest:tt)*
    ) => {
        $crate::__impl_derive_json!(@munch_fields
            (struct_impl_only $Name [$($T : $crate::codec::JsonSerialize),+] ['__de $(, $T : $crate::codec::JsonDeserialize<'__de>)+] [<$($T),+>] ['__de])
            [false] [] [] [] [] [trait] [always] { $($fields)* }
        );
        $crate::derive_json!($($rest)*);
    };
    (
        impl $Name:ident {
            $($fields:tt)*
        }
        $($rest:tt)*
    ) => {
        $crate::__impl_derive_json!(@munch_fields
            (struct_impl_only $Name [] ['__de] [] ['__de])
            [false] [] [] [] [] [trait] [always] { $($fields)* }
        );
        $crate::derive_json!($($rest)*);
    };
    (#[json(tag = $tag:literal)] $($rest:tt)*) => {
        $crate::__impl_derive_json!(@item_attrs [] [Some($tag)] $($rest)*);
    };
    (#[$m:meta] $($rest:tt)*) => {
        $crate::__impl_derive_json!(@item_attrs [#[$m]] [None] $($rest)*);
    };
    ($vis:vis struct $($rest:tt)*) => {
        $crate::__impl_derive_json!(@dispatch_struct [] $vis $($rest)*);
    };
    ($vis:vis enum $($rest:tt)*) => {
        $crate::__impl_derive_json!(@dispatch_enum [] [None] $vis $($rest)*);
    };
}

pub use crate::derive_json;

#[cfg(test)]
mod tests {
    use super::*;

    derive_json! {
        #[derive(Debug, Clone, PartialEq)]
        pub struct Order<'a> {
            pub id: u64,
            pub symbol: &'a str,
            pub note: Cow<'a, str>,
            pub qty: i32,
            pub price: f64,
            pub active: bool,
            pub tag: Option<&'a str>,
        }

        #[derive(Debug, Clone, PartialEq)]
        pub struct GeoFeature {
            pub id: u64,
            pub coords: Vec<[f64; 2]>,
            pub bbox: (f64, f64),
        }

        #[derive(Debug, Clone, PartialEq, Eq)]
        pub struct EmptyObj {}
    }

    #[test]
    fn zero_copy_struct_fast_path_and_reordered_unknown_duplicate_fallback() {
        let fast_json = br#"{"id":1001,"symbol":"TNK","note":"zero-copy","qty":-25,"price":99.25,"active":true,"tag":"fast"}"#;
        let ord: Order<'_> = from_slice(fast_json).unwrap();
        assert_eq!(ord.id, 1001);
        assert_eq!(ord.symbol, "TNK");
        assert_eq!(ord.note, "zero-copy");
        assert_eq!(ord.qty, -25);
        assert_eq!(ord.price, 99.25);
        assert!(ord.active);
        assert_eq!(ord.tag, Some("fast"));

        let base = fast_json.as_ptr() as usize;
        let end = base + fast_json.len();
        assert!((ord.symbol.as_ptr() as usize) >= base && (ord.symbol.as_ptr() as usize) < end);
        match &ord.note {
            Cow::Borrowed(s) => {
                assert!((s.as_ptr() as usize) >= base && (s.as_ptr() as usize) < end)
            }
            Cow::Owned(_) => panic!("expected Cow::Borrowed on clean string"),
        }

        let encoded = to_string(&ord).unwrap();
        assert_eq!(encoded.as_bytes(), fast_json);

        let pretty = to_string_pretty(&ord).unwrap();
        let from_pretty: Order<'_> = from_str(&pretty).unwrap();
        assert_eq!(from_pretty, ord);

        let messy = r#"{
            "unknown_head": {"deep": [1, 2, {"x": [true, false, null]}]},
            "price": 12.5,
            "symbol": "OLD",
            "id": 42,
            "note": "line1\nline2",
            "active": false,
            "qty": 10,
            "symbol": "NEW",
            "unknown_tail": [99, 100]
        }"#;
        let parsed_messy: Order<'_> = from_str(messy).unwrap();
        assert_eq!(parsed_messy.id, 42);
        assert_eq!(parsed_messy.symbol, "NEW");
        assert_eq!(parsed_messy.note, "line1\nline2");
        assert_eq!(parsed_messy.qty, 10);
        assert_eq!(parsed_messy.price, 12.5);
        assert!(!parsed_messy.active);
        assert_eq!(parsed_messy.tag, None);

        assert_eq!(from_str::<EmptyObj>("{}").unwrap(), EmptyObj {});
        assert_eq!(from_str::<EmptyObj>("{   }").unwrap(), EmptyObj {});
        assert_eq!(
            from_str::<EmptyObj>(r#"{"skip":[1,{"a":2}]}"#).unwrap(),
            EmptyObj {}
        );
        assert_eq!(to_string(&EmptyObj {}).unwrap(), "{}");

        assert!(from_str::<EmptyObj>(r#"{"a":1,}"#).is_err());
        assert!(from_str::<Order<'_>>(r#"{"id":1}"#).is_err());
    }

    #[test]
    fn primitives_tuples_maps_geo_pairs_raw_and_jsonc() {
        let feat = GeoFeature {
            id: 7,
            coords: alloc::vec![
                [-46.6333, -23.5505],
                [-43.1729, -22.9068],
                [139.6917, 35.6895]
            ],
            bbox: (-46.6333, 35.6895),
        };
        let feat_json = to_string(&feat).unwrap();
        let feat_rt: GeoFeature = from_str(&feat_json).unwrap();
        assert_eq!(feat_rt, feat);

        type BigTuple = (
            Option<i64>,
            Option<u64>,
            f64,
            bool,
            char,
            Vec<i64>,
            Vec<u64>,
            Vec<f64>,
            i128,
            u128,
        );
        let tup: BigTuple = (
            None,
            Some(u64::MAX),
            3.25,
            true,
            '🦝',
            alloc::vec![-100, 0, i64::MIN, i64::MAX],
            alloc::vec![0, 42, u64::MAX],
            alloc::vec![0.0, -1.5, 1e12],
            i128::MIN,
            u128::MAX,
        );
        let tup_json = to_string(&tup).unwrap();
        assert_eq!(from_str::<BigTuple>(&tup_json).unwrap(), tup);
        let tup_pretty = to_string_pretty(&tup).unwrap();
        assert_eq!(from_str::<BigTuple>(&tup_pretty).unwrap(), tup);

        assert!(to_string(&f64::NAN).is_err());
        assert!(to_string(&alloc::vec![1.0, f64::INFINITY]).is_err());

        let doc = br#"{"meta":{"v":1,"arr":[10,20]},"drop":[1,2,3]}"#;
        let map: BTreeMap<&str, RawJson<'_>> = from_slice(doc).unwrap();
        assert_eq!(map["meta"].get(), r#"{"v":1,"arr":[10,20]}"#);
        let skip_map: BTreeMap<&str, IgnoredAny> = from_slice(doc).unwrap();
        assert_eq!(skip_map.len(), 2);

        let mut bad_utf8 = br#"{"a":"alpha"}"#.to_vec();
        bad_utf8[7] = 0xFF;
        assert!(from_slice::<BTreeMap<&str, &str>>(&bad_utf8).is_err());

        let jsonc = "// header\n{\n  \"10\": true,\n  \"20\": false, /* trailing */\n}";
        let int_map: BTreeMap<u32, bool> = from_jsonc_str(jsonc).unwrap();
        assert_eq!(int_map.get(&10), Some(&true));
        assert_eq!(int_map.get(&20), Some(&false));
        assert_eq!(to_string(&int_map).unwrap(), r#"{"10":true,"20":false}"#);
    }

    #[test]
    fn ndjson_single_and_parallel_roundtrip() {
        let mut items = Vec::with_capacity(2_500);
        for i in 0..2_500u64 {
            items.push(Order {
                id: i,
                symbol: if i & 1 == 0 { "TNK" } else { "BPATH" },
                note: Cow::Borrowed("ndjson-stream-record-payload-0123456789"),
                qty: (i as i32) - 500,
                price: (i as f64) * 0.25 + 1.0,
                active: (i & 3) != 0,
                tag: if i & 1 == 0 { Some("simd") } else { None },
            });
        }
        let nd_1t = encode_ndjson(&items).unwrap();
        let nd_mt = encode_ndjson_par(&items).unwrap();
        assert_eq!(nd_1t, nd_mt);
        assert!(nd_1t.len() > 262_144);

        let dec_1t: Vec<Order<'_>> = decode_ndjson(&nd_1t).unwrap();
        let dec_mt: Vec<Order<'_>> = decode_ndjson_par(&nd_1t).unwrap();
        assert_eq!(dec_1t, items);
        assert_eq!(dec_mt, items);

        #[cfg(feature = "std")]
        {
            let mut streamed = Vec::new();
            encode_ndjson_to_writer(&mut streamed, &items).unwrap();
            assert_eq!(streamed, nd_1t);

            let mut read_back = Vec::with_capacity(items.len());
            for_each_ndjson_reader(std::io::Cursor::new(&streamed), |ord: OrderOwned| {
                read_back.push(ord.id);
                Ok(true)
            })
            .unwrap();
            assert_eq!(read_back.len(), items.len());
            assert_eq!(read_back[0], 0);
            assert_eq!(read_back[2_499], 2_499);

            // Force multi-chunk > 64 KiB streaming `to_writer` & `from_reader`.
            let mut w_out = Vec::new();
            to_writer(&mut w_out, &items).unwrap();
            let parsed_reader: Vec<OrderOwned> = from_reader(std::io::Cursor::new(&w_out)).unwrap();
            assert_eq!(parsed_reader.len(), items.len());
        }
    }

    fn is_zero_u32(v: &u32) -> bool {
        *v == 0
    }

    derive_json! {
        #[derive(Debug, Clone, PartialEq)]
        pub struct OrderOwned {
            pub id: u64,
            pub symbol: Box<str>,
            pub note: Arc<str>,
            pub qty: i32,
            pub price: f64,
            pub active: bool,
            pub tag: Option<Rc<str>>,
        }

        #[derive(Debug, Clone, PartialEq, Eq)]
        pub struct UserId(pub core::num::NonZeroU64);

        #[derive(Debug, Clone, PartialEq)]
        pub struct Point2f(pub f32, pub f32);

        #[derive(Debug, Clone, PartialEq, Eq)]
        pub struct MarkerUnit;

        #[derive(Debug, Clone, PartialEq)]
        pub struct Envelope<'a, T> {
            #[json(rename = "type", alias = "kind")]
            pub kind: &'a str,
            #[json(default = 7)]
            pub version: u32,
            #[json(default, skip_serializing_if = is_zero_u32)]
            pub retries: u32,
            #[json(skip_serializing_if_none)]
            pub trace: Option<&'a str>,
            #[json(skip)]
            pub local_cache: usize,
            pub payload: T,
        }

        #[derive(Debug, Clone, PartialEq, Eq)]
        pub enum Side {
            #[json(rename = "buy", alias = "BUY")]
            Buy,
            #[json(rename = "sell", alias = "SELL")]
            Sell,
        }

        #[derive(Debug, Clone, PartialEq)]
        pub enum WireMsg<'a> {
            #[json(rename = "hb")]
            Heartbeat,
            Uid(UserId),
            Coords(f64, f64),
            Trade {
                id: u64,
                #[json(rename = "sym")]
                symbol: &'a str,
                #[json(default)]
                side: Option<Side>,
            },
        }

        #[derive(Debug, Clone, PartialEq)]
        #[json(tag = "op")]
        pub enum TaggedEvent<'a> {
            #[json(rename = "ping")]
            Ping,
            #[json(rename = "exec", alias = "fill")]
            Exec {
                id: u64,
                #[json(rename = "sym")]
                symbol: &'a str,
                #[json(default = 1)]
                lots: u32,
                #[json(skip_serializing_if_none)]
                memo: Option<&'a str>,
            },
        }
    }

    #[test]
    fn derive_enums_attributes_generics_newtypes_dom_bridge_and_diagnostics() {
        // 1. Unit, externally tagged, and internally tagged enums (both tag-first and out-of-order!)
        assert_eq!(to_string(&Side::Buy).unwrap(), r#""buy""#);
        assert_eq!(from_str::<Side>(r#""BUY""#).unwrap(), Side::Buy);

        let ord_owned = OrderOwned {
            id: 501,
            symbol: "TNK".into(),
            note: Arc::from("smart-ptrs"),
            qty: -12,
            price: 99.5,
            active: true,
            tag: Some(Rc::from("v1")),
        };
        let ord_json = to_string(&ord_owned).unwrap();
        assert_eq!(from_str::<OrderOwned>(&ord_json).unwrap(), ord_owned);

        let msgs = alloc::vec![
            WireMsg::Heartbeat,
            WireMsg::Uid(UserId(core::num::NonZeroU64::new(42).unwrap())),
            WireMsg::Coords(12.5, -3.75),
            WireMsg::Trade {
                id: 9,
                symbol: "TNK",
                side: Some(Side::Sell),
            },
        ];
        let msgs_json = to_string(&msgs).unwrap();
        let msgs_rt: Vec<WireMsg<'_>> = from_str(&msgs_json).unwrap();
        assert_eq!(msgs_rt, msgs);
        assert_eq!(
            from_str::<Vec<WireMsg<'_>>>(&to_string_pretty(&msgs).unwrap()).unwrap(),
            msgs
        );

        let ev1 = TaggedEvent::Ping;
        assert_eq!(to_string(&ev1).unwrap(), r#"{"op":"ping"}"#);
        assert_eq!(
            from_str::<TaggedEvent<'_>>(r#"{"op":"ping","extra":1}"#).unwrap(),
            ev1
        );

        let ev2 = TaggedEvent::Exec {
            id: 77,
            symbol: "NVME",
            lots: 4,
            memo: None,
        };
        let ev2_json = to_string(&ev2).unwrap();
        assert_eq!(ev2_json, r#"{"op":"exec","id":77,"sym":"NVME","lots":4}"#);
        assert_eq!(from_str::<TaggedEvent<'_>>(&ev2_json).unwrap(), ev2);

        // Out-of-order tag at the very end of the JSON object still borrows zero-copy `&'de str`!
        let reordered_ev = br#"{"sym":"ZERO_COPY","id":88,"op":"fill"}"#;
        let parsed_reordered: TaggedEvent<'_> = from_slice(reordered_ev).unwrap();
        match parsed_reordered {
            TaggedEvent::Exec {
                id,
                symbol,
                lots,
                memo,
            } => {
                assert_eq!((id, symbol, lots, memo), (88, "ZERO_COPY", 1, None));
                let base = reordered_ev.as_ptr() as usize;
                assert!(
                    (symbol.as_ptr() as usize) >= base
                        && (symbol.as_ptr() as usize) < base + reordered_ev.len()
                );
            }
            _ => panic!("expected Exec"),
        }

        // 2. Attributes (`rename`, `alias`, `default`, `skip_serializing_if`, `skip_serializing_if_none`, `skip`), generics, tuple structs, unit structs, Duration, NonZero, FlatArena/Tape/Arena
        let env = Envelope {
            kind: "metric",
            version: 7,
            retries: 0,
            trace: None,
            local_cache: 999,
            payload: Point2f(1.5, -2.25),
        };
        let env_json = to_string(&env).unwrap();
        assert_eq!(
            env_json,
            r#"{"type":"metric","version":7,"payload":[1.5,-2.25]}"#
        );
        let env_alias: Envelope<'_, Point2f> =
            from_str(r#"{"kind":"metric","payload":[1.5,-2.25]}"#).unwrap();
        assert_eq!(env_alias.kind, "metric");
        assert_eq!(env_alias.version, 7);
        assert_eq!(env_alias.retries, 0);
        assert_eq!(env_alias.local_cache, 0);
        assert_eq!(env_alias.payload, Point2f(1.5, -2.25));

        assert_eq!(to_string(&MarkerUnit).unwrap(), "null");
        assert_eq!(from_str::<MarkerUnit>("null").unwrap(), MarkerUnit);

        assert!(from_str::<UserId>("0").is_err());
        let dur = core::time::Duration::new(12, 345_000_000);
        assert_eq!(
            from_str::<core::time::Duration>(&to_string(&dur).unwrap()).unwrap(),
            dur
        );

        // Dynamic FlatArena & Tape inside typed generic struct
        let dyn_src = r#"{"type":"dyn","payload":{"nested":[1,true,"ok"]}}"#;
        let flat_env: Envelope<'_, crate::tape::FlatArena> = from_str(dyn_src).unwrap();
        assert_eq!(
            to_string(&flat_env).unwrap(),
            r#"{"type":"dyn","version":7,"payload":{"nested":[1,true,"ok"]}}"#
        );
        let tape_env: Envelope<'_, crate::tape::Tape<'_>> = from_str(dyn_src).unwrap();
        assert_eq!(tape_env.payload.root().get("nested").unwrap().len(), 3);
        assert_eq!(
            to_string(&tape_env).unwrap(),
            r#"{"type":"dyn","version":7,"payload":{"nested":[1,true,"ok"]}}"#
        );

        #[cfg(feature = "dom")]
        {
            let dom_env: Envelope<'_, crate::value::Arena> = from_str(dyn_src).unwrap();
            assert_eq!(
                to_string(&dom_env).unwrap(),
                r#"{"type":"dyn","version":7,"payload":{"nested":[1,true,"ok"]}}"#
            );
        }

        // 3. Exact line, col, byte_offset, and JSONPath trail diagnostics!
        let bad_nested = "{\n  \"type\": \"batch\",\n  \"payload\": [\n    {\"id\": 1, \"sym\": \"A\"},\n    {\"id\": \"oops\", \"sym\": \"B\"}\n  ]\n}";
        let err = from_str::<Envelope<'_, Vec<WireMsg<'_>>>>(bad_nested).unwrap_err();
        // Wait: WireMsg expects externally tagged object {"Trade": ...}, let's test Envelope<Vec<Order>>!
        let _ = err;
        let bad_orders = "{\n  \"type\": \"batch\",\n  \"payload\": [\n    {\"id\":1,\"symbol\":\"A\",\"note\":\"n\",\"qty\":1,\"price\":1.0,\"active\":true},\n    {\"id\":2,\"symbol\":\"B\",\"note\":\"n\",\"qty\":\"bad\",\"price\":1.0,\"active\":true}\n  ]\n}";
        let oerr = from_str::<Envelope<'_, Vec<Order<'_>>>>(bad_orders).unwrap_err();
        assert_eq!(oerr.line(), 5);
        assert!(oerr.col() > 30);
        assert!(oerr.byte_offset() > 100);
        assert_eq!(oerr.path(), Some("$.payload[1].qty"));
        assert!(oerr.to_string().contains("$.payload[1].qty"));
    }
}
