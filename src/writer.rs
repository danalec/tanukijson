// SPDX-License-Identifier: Apache-2.0

//! Zero-DOM high-throughput SIMD streaming JSON writer (`no_std + alloc` and `std::io::Write`).
//!
//! [`JsonWriter`] streams compact or pretty-printed RFC 8259 JSON directly into a `Vec<u8>`
//! without constructing an `Arena` or [`Tape`](crate::Tape). String escaping uses
//! the runtime-dispatched AVX-512 / AVX2 / NEON / SWAR routines from `serialize`, integers use
//! `DIGITS2` / `to_bcd8` divisionless formatting, and `f64` uses shortest-roundtrip formatting.
//!
//! ```rust
//! use tanukijson::JsonWriter;
//!
//! let json = JsonWriter::build(|w| {
//!     w.object(|w| {
//!         w.field_u64("id", 42)
//!          .field_str("name", "tanuki \"simd\"")
//!          .field_bool("ok", true)
//!          .field_array("scores", |w| {
//!              w.value_f64(99.5).value_i64(-7);
//!          });
//!     });
//! });
//! assert_eq!(
//!     json,
//!     r#"{"id":42,"name":"tanuki \"simd\"","ok":true,"scores":[99.5,-7]}"#
//! );
//! ```

use crate::serialize::{
    DIGITS2_REF, push_f64_vec, push_i64_vec, push_nl_indent_vec, push_quoted_vec, push_u64_vec,
    select_escape_mode,
};
use crate::tape::{TapeNode, TapeValue};
use alloc::{string::String, vec::Vec};
use core::fmt;

/// Error returned by [`JsonWriter::try_value_f64`] when a floating-point number is `NaN` or `±Inf`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NonFiniteFloatError;

impl fmt::Display for NonFiniteFloatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("JSON does not allow NaN or infinite floating-point numbers")
    }
}

impl core::error::Error for NonFiniteFloatError {}

#[derive(Clone, Debug)]
struct WriterState {
    depth: usize,
    first: bool,
    after_key: bool,
    indent_step: u8,
    escape_mode: u8,
    kind_bits: u128,
    kind_overflow: Vec<u64>,
}

impl WriterState {
    #[inline]
    fn new(indent_step: u8) -> Self {
        Self {
            depth: 0,
            first: true,
            after_key: false,
            indent_step,
            escape_mode: select_escape_mode(),
            kind_bits: 0,
            kind_overflow: Vec::new(),
        }
    }

    #[inline(always)]
    fn push_kind(&mut self, is_object: bool) {
        let d = self.depth;
        if d < 128 {
            if is_object {
                self.kind_bits |= 1u128 << d;
            } else {
                self.kind_bits &= !(1u128 << d);
            }
        } else {
            let ext = d - 128;
            let word = ext >> 6;
            let bit = ext & 63;
            if word >= self.kind_overflow.len() {
                self.kind_overflow.resize(word + 1, 0);
            }
            if is_object {
                self.kind_overflow[word] |= 1u64 << bit;
            } else {
                self.kind_overflow[word] &= !(1u64 << bit);
            }
        }
        self.depth = d + 1;
    }

    #[inline(always)]
    fn in_object(&self) -> bool {
        if self.depth == 0 {
            return false;
        }
        let d = self.depth - 1;
        if d < 128 {
            ((self.kind_bits >> d) & 1) != 0
        } else {
            let ext = d - 128;
            ((self.kind_overflow[ext >> 6] >> (ext & 63)) & 1) != 0
        }
    }

    #[inline(always)]
    fn before_value(&mut self, out: &mut Vec<u8>) {
        if self.after_key {
            self.after_key = false;
            return;
        }
        debug_assert!(
            !self.in_object(),
            "JsonWriter: value written inside an object without calling key() first"
        );
        if self.depth > 0 {
            if self.indent_step > 0 {
                push_nl_indent_vec(out, !self.first, self.depth * (self.indent_step as usize));
            } else if !self.first {
                crate::bpath_prim::fast_push(out, b',');
            }
        }
        self.first = false;
    }

    #[inline(always)]
    fn begin_container(&mut self, out: &mut Vec<u8>, open: u8, is_object: bool) {
        self.before_value(out);
        crate::bpath_prim::fast_push(out, open);
        self.push_kind(is_object);
        self.first = true;
    }

    #[inline(always)]
    fn end_container(&mut self, out: &mut Vec<u8>, close: u8, expect_object: bool) {
        debug_assert!(
            self.depth > 0,
            "JsonWriter: unmatched end_object/end_array at root"
        );
        debug_assert!(
            !self.after_key,
            "JsonWriter: container closed while expecting a value after key()"
        );
        debug_assert_eq!(
            self.in_object(),
            expect_object,
            "JsonWriter: mismatched end_object/end_array for current container"
        );
        let next_depth = self.depth.saturating_sub(1);
        if !self.first && self.indent_step > 0 {
            push_nl_indent_vec(out, false, next_depth * (self.indent_step as usize));
        }
        crate::bpath_prim::fast_push(out, close);
        self.depth = next_depth;
        self.first = false;
        self.after_key = false;
    }

    #[inline]
    fn write_key(&mut self, out: &mut Vec<u8>, k: &str) {
        debug_assert!(
            self.in_object(),
            "JsonWriter::key() called outside an object"
        );
        debug_assert!(
            !self.after_key,
            "JsonWriter::key() called twice without writing a value"
        );
        if self.indent_step > 0 {
            push_nl_indent_vec(out, !self.first, self.depth * (self.indent_step as usize));
            push_quoted_vec::<true>(out, self.escape_mode, k, true);
        } else {
            if !self.first {
                crate::bpath_prim::fast_push(out, b',');
            }
            push_quoted_vec::<true>(out, self.escape_mode, k, false);
        }
        self.first = false;
        self.after_key = true;
    }
}

#[inline]
fn push_u128_vec(out: &mut Vec<u8>, mut v: u128) {
    if v <= u128::from(u64::MAX) {
        push_u64_vec(out, v as u64);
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
    out.extend_from_slice(&buf[pos..]);
}

#[inline]
fn push_i128_vec(out: &mut Vec<u8>, v: i128) {
    if let Ok(v64) = i64::try_from(v) {
        push_i64_vec(out, v64);
        return;
    }
    if v < 0 {
        out.push(b'-');
    }
    push_u128_vec(out, v.unsigned_abs());
}

/// Zero-DOM SIMD-accelerated streaming JSON writer backed by `&'a mut Vec<u8>`.
#[derive(Debug)]
pub struct JsonWriter<'a> {
    out: &'a mut Vec<u8>,
    state: WriterState,
}

impl<'a> JsonWriter<'a> {
    /// Create a compact streaming writer appending to `out`.
    #[inline]
    pub fn new(out: &'a mut Vec<u8>) -> Self {
        Self {
            out,
            state: WriterState::new(0),
        }
    }

    /// Create a pretty-printing streaming writer using 2-space indentation.
    #[inline]
    pub fn pretty(out: &'a mut Vec<u8>) -> Self {
        Self {
            out,
            state: WriterState::new(2),
        }
    }

    /// Create a streaming writer with custom `indent_spaces` per nesting level (`0` = compact).
    #[inline]
    pub fn with_indent(out: &'a mut Vec<u8>, indent_spaces: u8) -> Self {
        Self {
            out,
            state: WriterState::new(indent_spaces),
        }
    }

    /// Build a compact JSON `String` in one closure call.
    #[inline]
    pub fn build(f: impl FnOnce(&mut JsonWriter<'_>)) -> String {
        let mut buf = Vec::with_capacity(128);
        {
            let mut w = JsonWriter::new(&mut buf);
            f(&mut w);
        }
        // SAFETY: `JsonWriter` only emits valid UTF-8 bytes into a fresh `Vec<u8>`.
        unsafe { String::from_utf8_unchecked(buf) }
    }

    /// Build a 2-space pretty-printed JSON `String` in one closure call.
    #[inline]
    pub fn build_pretty(f: impl FnOnce(&mut JsonWriter<'_>)) -> String {
        let mut buf = Vec::with_capacity(128);
        {
            let mut w = JsonWriter::pretty(&mut buf);
            f(&mut w);
        }
        // SAFETY: `JsonWriter` only emits valid UTF-8 bytes into a fresh `Vec<u8>`.
        unsafe { String::from_utf8_unchecked(buf) }
    }

    /// Build a compact JSON `String` with fallible closure logic.
    #[inline]
    pub fn try_build<E>(f: impl FnOnce(&mut JsonWriter<'_>) -> Result<(), E>) -> Result<String, E> {
        let mut buf = Vec::with_capacity(128);
        {
            let mut w = JsonWriter::new(&mut buf);
            f(&mut w)?;
        }
        // SAFETY: `JsonWriter` only emits valid UTF-8 bytes into a fresh `Vec<u8>`.
        Ok(unsafe { String::from_utf8_unchecked(buf) })
    }

    /// Current container nesting depth (`0` at root).
    #[inline]
    pub fn depth(&self) -> usize {
        self.state.depth
    }

    /// Returns `true` when pretty indentation is active (`indent_spaces > 0`).
    #[inline]
    pub fn is_pretty(&self) -> bool {
        self.state.indent_step > 0
    }

    /// Returns `true` when all opened containers are closed and no trailing key awaits a value.
    #[inline]
    pub fn is_complete(&self) -> bool {
        self.state.depth == 0 && !self.state.after_key && !self.state.first
    }

    /// View the underlying output buffer bytes written so far.
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        self.out.as_slice()
    }

    /// View the underlying output buffer as `&str` if valid UTF-8.
    #[inline]
    pub fn as_str(&self) -> Option<&str> {
        core::str::from_utf8(self.out).ok()
    }

    /// Append a trailing newline (`\n`) and reset root state for writing the next NDJSON record.
    #[inline]
    pub fn finish_line(&mut self) -> &mut Self {
        debug_assert_eq!(
            self.state.depth, 0,
            "JsonWriter::finish_line() requires depth == 0"
        );
        debug_assert!(
            !self.state.after_key,
            "JsonWriter::finish_line() cannot follow an unmatched key()"
        );
        crate::bpath_prim::fast_push(self.out, b'\n');
        self.state.first = true;
        self.state.after_key = false;
        self
    }

    /// Open a JSON object (`{`).
    #[inline]
    pub fn begin_object(&mut self) -> &mut Self {
        self.state.begin_container(self.out, b'{', true);
        self
    }

    /// Close the current JSON object (`}`).
    #[inline]
    pub fn end_object(&mut self) -> &mut Self {
        self.state.end_container(self.out, b'}', true);
        self
    }

    /// Open a JSON array (`[`).
    #[inline]
    pub fn begin_array(&mut self) -> &mut Self {
        self.state.begin_container(self.out, b'[', false);
        self
    }

    /// Close the current JSON array (`]`).
    #[inline]
    pub fn end_array(&mut self) -> &mut Self {
        self.state.end_container(self.out, b']', false);
        self
    }

    /// Write an object (`{ ... }`) scoped to closure `f`.
    #[inline]
    pub fn object(&mut self, f: impl FnOnce(&mut Self)) -> &mut Self {
        self.begin_object();
        f(self);
        self.end_object()
    }

    /// Write an array (`[ ... ]`) scoped to closure `f`.
    #[inline]
    pub fn array(&mut self, f: impl FnOnce(&mut Self)) -> &mut Self {
        self.begin_array();
        f(self);
        self.end_array()
    }

    /// Write an object (`{ ... }`) scoped to fallible closure `f`.
    #[inline]
    pub fn try_object<E>(
        &mut self,
        f: impl FnOnce(&mut Self) -> Result<(), E>,
    ) -> Result<&mut Self, E> {
        self.begin_object();
        f(self)?;
        Ok(self.end_object())
    }

    /// Write an array (`[ ... ]`) scoped to fallible closure `f`.
    #[inline]
    pub fn try_array<E>(
        &mut self,
        f: impl FnOnce(&mut Self) -> Result<(), E>,
    ) -> Result<&mut Self, E> {
        self.begin_array();
        f(self)?;
        Ok(self.end_array())
    }

    /// Write an escaped object property key (`"key":` or `"key": `).
    #[inline]
    pub fn key(&mut self, k: &str) -> &mut Self {
        self.state.write_key(self.out, k);
        self
    }

    /// Write JSON `null`.
    #[inline]
    pub fn value_null(&mut self) -> &mut Self {
        self.state.before_value(self.out);
        crate::bpath_prim::fast_extend_bytes(self.out, b"null");
        self
    }

    /// Write JSON `true` or `false`.
    #[inline]
    pub fn value_bool(&mut self, v: bool) -> &mut Self {
        self.state.before_value(self.out);
        crate::bpath_prim::fast_extend_bytes(self.out, if v { b"true" } else { b"false" });
        self
    }

    /// Write a signed 64-bit integer.
    #[inline]
    pub fn value_i64(&mut self, v: i64) -> &mut Self {
        self.state.before_value(self.out);
        push_i64_vec(self.out, v);
        self
    }

    /// Write an unsigned 64-bit integer.
    #[inline]
    pub fn value_u64(&mut self, v: u64) -> &mut Self {
        self.state.before_value(self.out);
        push_u64_vec(self.out, v);
        self
    }

    /// Write a signed 128-bit integer.
    #[inline]
    pub fn value_i128(&mut self, v: i128) -> &mut Self {
        self.state.before_value(self.out);
        push_i128_vec(self.out, v);
        self
    }

    /// Write an unsigned 128-bit integer.
    #[inline]
    pub fn value_u128(&mut self, v: u128) -> &mut Self {
        self.state.before_value(self.out);
        push_u128_vec(self.out, v);
        self
    }

    /// Write a 64-bit IEEE-754 float (non-finite values emit `null`, matching `to_string`).
    #[inline]
    pub fn value_f64(&mut self, v: f64) -> &mut Self {
        self.state.before_value(self.out);
        push_f64_vec(self.out, v);
        self
    }

    /// Write a finite 64-bit IEEE-754 float, or return [`NonFiniteFloatError`] on `NaN`/`±Inf`.
    #[inline]
    pub fn try_value_f64(&mut self, v: f64) -> Result<&mut Self, NonFiniteFloatError> {
        if !v.is_finite() {
            return Err(NonFiniteFloatError);
        }
        Ok(self.value_f64(v))
    }

    /// Write a SIMD-escaped JSON string (`"..."`).
    #[inline]
    pub fn value_str(&mut self, s: &str) -> &mut Self {
        self.state.before_value(self.out);
        push_quoted_vec::<false>(self.out, self.state.escape_mode, s, false);
        self
    }

    /// Write a pre-formatted raw JSON fragment verbatim (e.g., from [`RawValue`](crate::RawValue)).
    #[inline]
    pub fn value_raw(&mut self, raw_json: &str) -> &mut Self {
        self.state.before_value(self.out);
        self.out.extend_from_slice(raw_json.as_bytes());
        self
    }

    /// Stream an existing [`TapeValue`] subtree directly into this writer without building a DOM.
    pub fn value_tape(&mut self, val: TapeValue<'_, '_>) -> &mut Self {
        if !self.is_pretty() {
            self.state.before_value(self.out);
            val.to_json_into(self.out);
            return self;
        }
        match val.node() {
            TapeNode::Null => {
                self.value_null();
            }
            TapeNode::Bool(b) => {
                self.value_bool(b);
            }
            TapeNode::I64(i) => {
                self.value_i64(i);
            }
            TapeNode::U64(u) => {
                self.value_u64(u);
            }
            TapeNode::F64(f) => {
                self.value_f64(f);
            }
            TapeNode::StrBorrowed { .. } | TapeNode::StrOwned { .. } => {
                self.value_str(val.as_str().unwrap_or(""));
            }
            TapeNode::Array { .. } => {
                self.begin_array();
                for elem in val.array_iter() {
                    self.value_tape(elem);
                }
                self.end_array();
            }
            TapeNode::Object { .. } => {
                self.begin_object();
                for (k, v) in val.object_iter() {
                    self.key(k).value_tape(v);
                }
                self.end_object();
            }
        }
        self
    }

    /// Shorthand for `self.key(k).value_null()`.
    #[inline]
    pub fn field_null(&mut self, k: &str) -> &mut Self {
        self.key(k).value_null()
    }

    /// Shorthand for `self.key(k).value_bool(v)`.
    #[inline]
    pub fn field_bool(&mut self, k: &str, v: bool) -> &mut Self {
        self.key(k).value_bool(v)
    }

    /// Shorthand for `self.key(k).value_i64(v)`.
    #[inline]
    pub fn field_i64(&mut self, k: &str, v: i64) -> &mut Self {
        self.key(k).value_i64(v)
    }

    /// Shorthand for `self.key(k).value_u64(v)`.
    #[inline]
    pub fn field_u64(&mut self, k: &str, v: u64) -> &mut Self {
        self.key(k).value_u64(v)
    }

    /// Shorthand for `self.key(k).value_f64(v)`.
    #[inline]
    pub fn field_f64(&mut self, k: &str, v: f64) -> &mut Self {
        self.key(k).value_f64(v)
    }

    /// Shorthand for `self.key(k).value_str(v)`.
    #[inline]
    pub fn field_str(&mut self, k: &str, v: &str) -> &mut Self {
        self.key(k).value_str(v)
    }

    /// Shorthand for `self.key(k).value_raw(raw_json)`.
    #[inline]
    pub fn field_raw(&mut self, k: &str, raw_json: &str) -> &mut Self {
        self.key(k).value_raw(raw_json)
    }

    /// Shorthand for `self.key(k).object(f)`.
    #[inline]
    pub fn field_object(&mut self, k: &str, f: impl FnOnce(&mut Self)) -> &mut Self {
        self.key(k).object(f)
    }

    /// Shorthand for `self.key(k).array(f)`.
    #[inline]
    pub fn field_array(&mut self, k: &str, f: impl FnOnce(&mut Self)) -> &mut Self {
        self.key(k).array(f)
    }
}

/// Chunk-flushing zero-DOM JSON writer backed by any [`std::io::Write`] sink.
///
/// Buffers output in a reusable 64 KiB byte buffer and automatically flushes completed chunks
/// to the underlying writer so arbitrarily large JSON or NDJSON streams run in `O(1)` memory.
#[cfg(feature = "std")]
#[cfg_attr(docsrs, doc(cfg(feature = "std")))]
pub struct JsonIoWriter<W: std::io::Write> {
    inner: W,
    buf: Vec<u8>,
    state: WriterState,
    flush_threshold: usize,
}

#[cfg(feature = "std")]
impl<W: std::io::Write> JsonIoWriter<W> {
    const DEFAULT_FLUSH_THRESHOLD: usize = 64 * 1024;

    /// Wrap `inner` in a compact streaming JSON writer with a 64 KiB auto-flush buffer.
    #[inline]
    pub fn new(inner: W) -> Self {
        Self::with_indent_and_capacity(inner, 0, Self::DEFAULT_FLUSH_THRESHOLD)
    }

    /// Wrap `inner` in a 2-space pretty-printing streaming JSON writer with a 64 KiB buffer.
    #[inline]
    pub fn pretty(inner: W) -> Self {
        Self::with_indent_and_capacity(inner, 2, Self::DEFAULT_FLUSH_THRESHOLD)
    }

    /// Wrap `inner` with custom `indent_spaces` (`0` = compact) and auto-flush threshold in bytes.
    #[inline]
    pub fn with_indent_and_capacity(inner: W, indent_spaces: u8, flush_threshold: usize) -> Self {
        let cap = flush_threshold.max(1024);
        Self {
            inner,
            buf: Vec::with_capacity(cap.saturating_add(256)),
            state: WriterState::new(indent_spaces),
            flush_threshold: cap,
        }
    }

    /// Current container nesting depth (`0` at root).
    #[inline]
    pub fn depth(&self) -> usize {
        self.state.depth
    }

    #[inline(always)]
    fn maybe_flush(&mut self) -> std::io::Result<()> {
        if self.buf.len() >= self.flush_threshold {
            self.flush_buf()?;
        }
        Ok(())
    }

    #[inline]
    fn flush_buf(&mut self) -> std::io::Result<()> {
        if !self.buf.is_empty() {
            self.inner.write_all(&self.buf)?;
            self.buf.clear();
        }
        Ok(())
    }

    /// Run a batch of [`JsonWriter`] calls into the internal buffer and flush if over threshold.
    #[inline]
    pub fn write_step<R>(
        &mut self,
        f: impl FnOnce(&mut JsonWriter<'_>) -> R,
    ) -> std::io::Result<R> {
        let state = core::mem::replace(&mut self.state, WriterState::new(0));
        let mut jw = JsonWriter {
            out: &mut self.buf,
            state,
        };
        let res = f(&mut jw);
        self.state = jw.state;
        self.maybe_flush()?;
        Ok(res)
    }

    /// Open a JSON object (`{`).
    #[inline]
    pub fn begin_object(&mut self) -> std::io::Result<()> {
        self.state.begin_container(&mut self.buf, b'{', true);
        self.maybe_flush()
    }

    /// Close the current JSON object (`}`).
    #[inline]
    pub fn end_object(&mut self) -> std::io::Result<()> {
        self.state.end_container(&mut self.buf, b'}', true);
        self.maybe_flush()
    }

    /// Open a JSON array (`[`).
    #[inline]
    pub fn begin_array(&mut self) -> std::io::Result<()> {
        self.state.begin_container(&mut self.buf, b'[', false);
        self.maybe_flush()
    }

    /// Close the current JSON array (`]`).
    #[inline]
    pub fn end_array(&mut self) -> std::io::Result<()> {
        self.state.end_container(&mut self.buf, b']', false);
        self.maybe_flush()
    }

    /// Write an escaped object property key (`"key":` or `"key": `).
    #[inline]
    pub fn key(&mut self, k: &str) -> std::io::Result<()> {
        self.state.write_key(&mut self.buf, k);
        self.maybe_flush()
    }

    /// Write JSON `null`.
    #[inline]
    pub fn value_null(&mut self) -> std::io::Result<()> {
        self.state.before_value(&mut self.buf);
        crate::bpath_prim::fast_extend_bytes(&mut self.buf, b"null");
        self.maybe_flush()
    }

    /// Write JSON `true` or `false`.
    #[inline]
    pub fn value_bool(&mut self, v: bool) -> std::io::Result<()> {
        self.state.before_value(&mut self.buf);
        crate::bpath_prim::fast_extend_bytes(&mut self.buf, if v { b"true" } else { b"false" });
        self.maybe_flush()
    }

    /// Write a signed 64-bit integer.
    #[inline]
    pub fn value_i64(&mut self, v: i64) -> std::io::Result<()> {
        self.state.before_value(&mut self.buf);
        push_i64_vec(&mut self.buf, v);
        self.maybe_flush()
    }

    /// Write an unsigned 64-bit integer.
    #[inline]
    pub fn value_u64(&mut self, v: u64) -> std::io::Result<()> {
        self.state.before_value(&mut self.buf);
        push_u64_vec(&mut self.buf, v);
        self.maybe_flush()
    }

    /// Write a 64-bit IEEE-754 float (non-finite emits `null`).
    #[inline]
    pub fn value_f64(&mut self, v: f64) -> std::io::Result<()> {
        self.state.before_value(&mut self.buf);
        push_f64_vec(&mut self.buf, v);
        self.maybe_flush()
    }

    /// Write a SIMD-escaped JSON string (`"..."`).
    #[inline]
    pub fn value_str(&mut self, s: &str) -> std::io::Result<()> {
        self.state.before_value(&mut self.buf);
        push_quoted_vec::<false>(&mut self.buf, self.state.escape_mode, s, false);
        self.maybe_flush()
    }

    /// Write a pre-formatted raw JSON fragment verbatim.
    #[inline]
    pub fn value_raw(&mut self, raw_json: &str) -> std::io::Result<()> {
        self.state.before_value(&mut self.buf);
        self.buf.extend_from_slice(raw_json.as_bytes());
        self.maybe_flush()
    }

    /// Emit `\n` after a completed root value and reset for the next NDJSON line.
    #[inline]
    pub fn finish_line(&mut self) -> std::io::Result<()> {
        debug_assert_eq!(
            self.state.depth, 0,
            "JsonIoWriter::finish_line() requires depth == 0"
        );
        self.buf.push(b'\n');
        self.state.first = true;
        self.state.after_key = false;
        self.maybe_flush()
    }

    /// Flush all buffered bytes and call `flush()` on the underlying writer.
    #[inline]
    pub fn flush(&mut self) -> std::io::Result<()> {
        self.flush_buf()?;
        self.inner.flush()
    }

    /// Flush any remaining buffered bytes and return the underlying writer `W`.
    #[inline]
    pub fn into_inner(mut self) -> std::io::Result<W> {
        self.flush_buf()?;
        Ok(self.inner)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tape::parse_tape;

    #[test]
    fn compact_and_pretty_match_expected_layout() {
        let write_doc = |w: &mut JsonWriter<'_>| {
            w.object(|w| {
                w.field_str("greeting", "olá \"tanuki\"\nlinha 2")
                    .field_i64("neg", -123_456_789)
                    .field_u64("big", u64::MAX)
                    .field_f64("pi", 3.25)
                    .field_f64("nan", f64::NAN)
                    .field_bool("flag", false)
                    .field_null("none")
                    .field_object("empty_obj", |_| {})
                    .field_array("empty_arr", |_| {})
                    .field_array("nested", |w| {
                        w.array(|w| {
                            w.value_i64(1).value_i64(2);
                        })
                        .array(|_| {})
                        .object(|w| {
                            w.field_object("inner", |w| {
                                w.field_bool("k", true);
                            });
                        });
                    });
            });
        };

        let compact = JsonWriter::build(write_doc);
        assert_eq!(
            compact,
            r#"{"greeting":"olá \"tanuki\"\nlinha 2","neg":-123456789,"big":18446744073709551615,"pi":3.25,"nan":null,"flag":false,"none":null,"empty_obj":{},"empty_arr":[],"nested":[[1,2],[],{"inner":{"k":true}}]}"#
        );

        let with_raw = JsonWriter::build(|w| {
            w.object(|w| {
                w.field_raw("raw", r#"{"k":true}"#);
            });
        });
        assert_eq!(with_raw, r#"{"raw":{"k":true}}"#);

        let pretty = JsonWriter::build_pretty(write_doc);
        #[cfg(feature = "dom")]
        {
            let arena = crate::parse(&compact).unwrap();
            let dom_pretty = crate::to_string_pretty(arena.root(), &arena);
            assert_eq!(pretty, dom_pretty);
        }
        let tape = parse_tape(&pretty).unwrap();
        let replayed = JsonWriter::build(|w| {
            w.value_tape(tape.root());
        });
        assert_eq!(replayed, compact);
        let replayed_pretty = JsonWriter::build_pretty(|w| {
            w.value_tape(tape.root());
        });
        assert_eq!(replayed_pretty, pretty);
    }

    #[test]
    fn i128_u128_ndjson_and_deep_nesting() {
        let mut buf = Vec::new();
        let mut w = JsonWriter::new(&mut buf);
        w.array(|w| {
            w.value_i128(i128::MIN)
                .value_i128(i128::MAX)
                .value_u128(u128::MAX);
        });
        assert!(w.is_complete());
        w.finish_line();
        w.object(|w| {
            w.field_u64("line", 2);
        });
        w.finish_line();
        let text = core::str::from_utf8(w.as_bytes()).unwrap();
        let mut lines = text.lines();
        assert_eq!(
            lines.next().unwrap(),
            "[-170141183460469231731687303715884105728,170141183460469231731687303715884105727,340282366920938463463374607431768211455]"
        );
        assert_eq!(lines.next().unwrap(), r#"{"line":2}"#);
        assert!(lines.next().is_none());

        // Depth > 128 overflow bitset coverage
        let deep = JsonWriter::build(|w| {
            for _ in 0..140 {
                w.begin_array();
            }
            w.value_u64(7);
            for _ in 0..140 {
                w.end_array();
            }
        });
        assert_eq!(deep.len(), 140 * 2 + 1);
        assert_eq!(&deep.as_bytes()[..140], &[b'['; 140]);
        assert_eq!(deep.as_bytes()[140], b'7');
        assert_eq!(&deep.as_bytes()[141..], &[b']'; 140]);
    }

    #[test]
    fn try_value_f64_rejects_non_finite() {
        let mut buf = Vec::new();
        let mut w = JsonWriter::new(&mut buf);
        assert_eq!(w.try_value_f64(f64::NAN).unwrap_err(), NonFiniteFloatError);
        assert_eq!(
            w.try_value_f64(f64::INFINITY).unwrap_err(),
            NonFiniteFloatError
        );
        w.try_value_f64(1.5).unwrap();
        assert_eq!(w.as_str(), Some("1.5"));
    }

    #[cfg(feature = "std")]
    #[test]
    fn io_writer_streams_with_bounded_buffer() {
        let mut sink = Vec::new();
        let mut w = JsonIoWriter::with_indent_and_capacity(&mut sink, 0, 1024);
        w.begin_array().unwrap();
        for i in 0..500u64 {
            w.write_step(|jw| {
                jw.object(|jw| {
                    jw.field_u64("idx", i)
                        .field_str("payload", "abcdefghijklmnopqrstuvwxyz0123456789");
                });
            })
            .unwrap();
        }
        w.end_array().unwrap();
        let out = w.into_inner().unwrap();
        let tape = parse_tape(core::str::from_utf8(out).unwrap()).unwrap();
        assert_eq!(tape.root().len(), 500);
        assert_eq!(
            tape.root()
                .get_index(499)
                .and_then(|n| n.get("idx"))
                .and_then(|n| n.as_u64()),
            Some(499)
        );
    }
}
