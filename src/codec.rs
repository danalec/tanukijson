// SPDX-License-Identifier: Apache-2.0

//! Ultra-fast zero-dependency typed JSON & NDJSON codec (`no_std + alloc` and `std`).
//!
//! Built directly on Stage-1 [`TokenOndemand`] (`*const u32` token stream) and [`CodecWriter`]
//! SIMD pointer writers with **zero external third-party crates**:
//!
//! - **Speculative 1-instruction struct key matching**: [`derive_json!`] compiles expected
//!   in-order `"field":` headers to immediate word comparisons on the Stage-1 token cursor without
//!   constructing `&str` slices, unescaping keys, or bouncing through visitor vtables/traits,
//!   falling back automatically to out-of-order scanning + 4-way pipelined MLP subtree skipping
//!   when fields arrive reordered, omitted (`Option<T>`), duplicated, or with unknown keys.
//! - **Compile-time pre-quoted struct serialization**: [`derive_json!`] fuses `{"field":` and
//!   `,"field":` headers at compile time as constant byte stores directly into the raw output
//!   pointer inside a whole-pass AVX-512 / AVX2 / NEON / SWAR region, with zero runtime key
//!   escaping and zero `first` / `after_key` state-machine branches.
//! - **Specialized numeric & GeoJSON pair fast paths**: `Vec<f64>`, `Vec<u64>`, `Vec<i64>`,
//!   `[f64; 2]`, `(f64, f64)`, and `Vec<[f64; 2]>` route through register-resident token loops
//!   and 2-way software-pipelined `write_f64_pair_ptr` decimal formatting.
//! - **Single-core & multi-core (`WorkerPool`) NDJSON**: [`for_each_ndjson`], [`decode_ndjson`],
//!   [`decode_ndjson_par`], [`encode_ndjson`], and [`encode_ndjson_par`] stream and parallelize
//!   typed structs (including zero-copy `&'de str` borrowing structs!).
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
        }
    }

    #[cold]
    #[inline(never)]
    fn msg_static(msg: &'static str) -> Self {
        Self {
            message: String::from(msg),
            line: 0,
            col: 0,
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
}

impl fmt::Display for CodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.line > 0 {
            write!(
                f,
                "{} at line {}, column {}",
                self.message, self.line, self.col
            )
        } else {
            f.write_str(&self.message)
        }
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

// ---------------------------------------------------------------------------
// CodecWriter — Direct Raw-Pointer Monomorphized Serializer
// ---------------------------------------------------------------------------

/// High-throughput monomorphized JSON writer (`PRETTY = false` compact, `PRETTY = true` 2-space).
///
/// Unlike stateful streaming builders, [`CodecWriter`] carries zero `first` / `after_key` /
/// container-stack bitset overhead in compact mode because each [`JsonSerialize`] implementation
/// emits a self-contained JSON value directly into the underlying byte pointer.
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

    #[inline(always)]
    fn finish(self) {
        self.raw.finish();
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

// ---------------------------------------------------------------------------
// CodecReader & Struct Cursor Helpers
// ---------------------------------------------------------------------------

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
        match self.val.as_bool()? {
            Some(v) => Ok(v),
            None => Err(CodecError::msg_static("expected JSON boolean")),
        }
    }

    /// Consume an unsigned 64-bit integer.
    #[inline(always)]
    pub fn read_u64(self) -> Result<u64, CodecError> {
        match self.val.as_u64()? {
            Some(v) => Ok(v),
            None => Err(CodecError::msg_static("expected 64-bit unsigned integer")),
        }
    }

    /// Consume a signed 64-bit integer.
    #[inline(always)]
    pub fn read_i64(self) -> Result<i64, CodecError> {
        match self.val.as_i64()? {
            Some(v) => Ok(v),
            None => Err(CodecError::msg_static("expected 64-bit signed integer")),
        }
    }

    /// Consume an unsigned 128-bit integer.
    #[inline]
    pub fn read_u128(self) -> Result<u128, CodecError> {
        let raw = self.val.raw_slice()?;
        raw.parse::<u128>()
            .map_err(|_| CodecError::msg_static("expected 128-bit unsigned integer"))
    }

    /// Consume a signed 128-bit integer.
    #[inline]
    pub fn read_i128(self) -> Result<i128, CodecError> {
        let raw = self.val.raw_slice()?;
        raw.parse::<i128>()
            .map_err(|_| CodecError::msg_static("expected 128-bit signed integer"))
    }

    /// Consume an IEEE-754 `f64` number.
    #[inline(always)]
    pub fn read_f64(self) -> Result<f64, CodecError> {
        match self.val.as_f64()? {
            Some(v) => Ok(v),
            None => Err(CodecError::msg_static("expected floating-point number")),
        }
    }

    /// Borrow a zero-copy `&'de str` straight from the input slice (no scratch touch).
    ///
    /// Returns an error if the JSON string contains backslash escapes; use `Cow<'de, str>` or
    /// `String` for fields that may contain escape sequences.
    #[inline(always)]
    pub fn read_borrowed_str(self) -> Result<&'de str, CodecError> {
        match self.val.into_borrowed_str_only()? {
            Ok(s) => Ok(s),
            Err(true) => Err(CodecError::msg_static(
                "cannot borrow escaped JSON string as &str; use Cow<str> or String",
            )),
            Err(false) => Err(CodecError::msg_static("expected JSON string")),
        }
    }

    /// Read a JSON string into `Cow<'de, str>`, borrowing zero-copy when unescaped.
    #[inline(always)]
    pub fn read_cow_str(self) -> Result<Cow<'de, str>, CodecError> {
        match self.val.as_str()? {
            Some(c) => Ok(c),
            None => Err(CodecError::msg_static("expected JSON string")),
        }
    }

    /// Read a JSON string into an owned `String`.
    #[inline(always)]
    pub fn read_string(self) -> Result<String, CodecError> {
        match self.val.decode_str_ref(self.scratch)? {
            Some(DecodedStr::Borrowed(s) | DecodedStr::Unescaped(s)) => Ok(s.to_owned()),
            None => Err(CodecError::msg_static("expected JSON string")),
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
    #[inline(always)]
    pub fn __begin_object(
        self,
    ) -> Result<(CodecObjectCursor<'c, 'de, 's>, &'b mut Vec<u8>), CodecError> {
        let obj = self.val.object()?;
        Ok((CodecObjectCursor { obj }, self.scratch))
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

// ---------------------------------------------------------------------------
// Core Zero-Dep Traits: JsonSerialize, JsonDeserialize<'de>, JsonMapKey
// ---------------------------------------------------------------------------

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
        while let Some(elem) = arr.next_value()? {
            let v = Self::json_deserialize(CodecReader::new(elem, scratch))?;
            fast_push(&mut out, v);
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

// ---------------------------------------------------------------------------
// Public Entry Points (Single Document, JSONC, Streaming & Multi-Core NDJSON)
// ---------------------------------------------------------------------------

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

/// Serialize `value` as compact JSON into any [`std::io::Write`] sink.
#[cfg(feature = "std")]
#[cfg_attr(docsrs, doc(cfg(feature = "std")))]
pub fn to_writer<W: std::io::Write, T: JsonSerialize + ?Sized>(
    mut writer: W,
    value: &T,
) -> Result<(), CodecError> {
    let bytes = to_vec(value)?;
    writer
        .write_all(&bytes)
        .map_err(|e| CodecError::custom(format!("I/O write error: {e}")))
}

/// Serialize `value` as 2-space pretty-printed JSON into any [`std::io::Write`] sink.
#[cfg(feature = "std")]
#[cfg_attr(docsrs, doc(cfg(feature = "std")))]
pub fn to_writer_pretty<W: std::io::Write, T: JsonSerialize + ?Sized>(
    mut writer: W,
    value: &T,
) -> Result<(), CodecError> {
    let bytes = to_vec_pretty(value)?;
    writer
        .write_all(&bytes)
        .map_err(|e| CodecError::custom(format!("I/O write error: {e}")))
}

// ---------------------------------------------------------------------------
// Streaming & Multi-Core NDJSON Typed APIs
// ---------------------------------------------------------------------------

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
    for r in &results {
        match r {
            Ok(v) => total += v.len(),
            Err(e) => return Err(e.clone()),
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

// ---------------------------------------------------------------------------
// Built-in Implementations for Primitives, Strings, Arrays, Tuples & Maps
// ---------------------------------------------------------------------------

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
        val.into_number()?
            .ok_or_else(|| CodecError::msg_static("expected JSON number"))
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
                    let n = r.read_u64()?;
                    <$ty>::try_from(n)
                        .map_err(|_| CodecError::msg_static("unsigned integer out of target range"))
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
                    let n = r.read_i64()?;
                    <$ty>::try_from(n)
                        .map_err(|_| CodecError::msg_static("signed integer out of target range"))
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
    fn json_serialize<const PRETTY: bool>(
        &self,
        w: &mut CodecWriter<'_, PRETTY>,
    ) -> Result<(), CodecError> {
        w.write_f64(f64::from(*self))
    }
}

impl<'de> JsonDeserialize<'de> for f32 {
    #[inline(always)]
    fn json_deserialize(r: CodecReader<'_, 'de, '_, '_>) -> Result<Self, CodecError> {
        Ok(r.read_f64()? as f32)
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
        let s = match val.decode_str_ref(scratch)? {
            Some(DecodedStr::Borrowed(s) | DecodedStr::Unescaped(s)) => s,
            None => {
                return Err(CodecError::msg_static(
                    "expected single-character JSON string",
                ));
            }
        };
        let mut chars = s.chars();
        let ch = chars
            .next()
            .ok_or_else(|| CodecError::msg_static("expected single character, got empty string"))?;
        if chars.next().is_some() {
            return Err(CodecError::msg_static(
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
            let elem = arr.next_value()?.ok_or_else(|| {
                CodecError::msg_static("fewer elements in JSON array than fixed array length")
            })?;
            let item = T::json_deserialize(CodecReader::new(elem, scratch))?;
            guard.slots[guard.init].write(item);
            guard.init += 1;
        }
        if arr.next_value()?.is_some() {
            return Err(CodecError::msg_static(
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
            let mut arr = val.array()?;
            let mut out: Vec<Self> = Vec::with_capacity(16);
            arr.for_each_f64_pair(|x, y| {
                if let (Some(a), Some(b)) = (T::__from_f64(x), T::__from_f64(y)) {
                    let mut pair: [MaybeUninit<T>; N] = [const { MaybeUninit::uninit() }; N];
                    pair[0].write(a);
                    pair[1].write(b);
                    // SAFETY: `N == 2` and both indices `0` and `1` were just initialized.
                    let elem =
                        unsafe { (&pair as *const [MaybeUninit<T>; N] as *const [T; N]).read() };
                    fast_push(&mut out, elem);
                }
            })?;
            return Ok(out);
        }
        let (val, scratch) = r.into_parts();
        let mut arr = val.array()?;
        let mut out = Vec::new();
        while let Some(elem) = arr.next_value()? {
            let v = Self::json_deserialize(CodecReader::new(elem, scratch))?;
            fast_push(&mut out, v);
        }
        Ok(out)
    }
}

#[inline]
fn next_tuple_elem<'c, 'de, 's, 'b, T: JsonDeserialize<'de>>(
    arr: &mut ArrayCursor<'c, 'de, 's>,
    scratch: &'b mut Vec<u8>,
) -> Result<T, CodecError> {
    let elem = arr
        .next_value()?
        .ok_or_else(|| CodecError::msg_static("fewer elements in JSON array than tuple arity"))?;
    T::json_deserialize(CodecReader::new(elem, scratch))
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
        let v0 = next_tuple_elem::<T0>(&mut arr, scratch)?;
        let v1 = next_tuple_elem::<T1>(&mut arr, scratch)?;
        if arr.next_value()?.is_some() {
            return Err(CodecError::msg_static(
                "trailing elements in JSON tuple array",
            ));
        }
        Ok((v0, v1))
    }

    #[inline]
    fn json_deserialize_vec(r: CodecReader<'_, 'de, '_, '_>) -> Result<Vec<Self>, CodecError> {
        if T0::__from_f64(0.0).is_some() && T1::__from_f64(0.0).is_some() {
            let (val, _) = r.into_parts();
            let mut arr = val.array()?;
            let mut out = Vec::with_capacity(16);
            arr.for_each_f64_pair(|x, y| {
                if let (Some(a), Some(b)) = (T0::__from_f64(x), T1::__from_f64(y)) {
                    fast_push(&mut out, (a, b));
                }
            })?;
            return Ok(out);
        }
        let (val, scratch) = r.into_parts();
        let mut arr = val.array()?;
        let mut out = Vec::new();
        while let Some(elem) = arr.next_value()? {
            let v = Self::json_deserialize(CodecReader::new(elem, scratch))?;
            fast_push(&mut out, v);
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
        let v0 = next_tuple_elem::<T0>(&mut arr, scratch)?;
        if arr.next_value()?.is_some() {
            return Err(CodecError::msg_static(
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
                    let v0 = next_tuple_elem::<$t0>(&mut arr, scratch)?;
                    $(let $t = next_tuple_elem::<$t>(&mut arr, scratch)?;)+
                    if arr.next_value()?.is_some() {
                        return Err(CodecError::msg_static("trailing elements in JSON tuple array"));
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

// Map Key Implementations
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
            let v = V::json_deserialize(CodecReader::new(fval, scratch))?;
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
            let v = V::json_deserialize(CodecReader::new(fval, scratch))?;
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

// ---------------------------------------------------------------------------
// Declarative Zero-Proc-Macro `derive_json!`
// ---------------------------------------------------------------------------

#[doc(hidden)]
#[macro_export]
macro_rules! __impl_derive_json {
    // Empty struct (with lifetime)
    (@impl [$lt:lifetime] [$de:lifetime] $Name:ident {}) => {
        impl<$lt> $crate::codec::JsonSerialize for $Name<$lt> {
            const MIN_JSON_BYTES: usize = 2;
            #[inline(always)]
            fn json_serialize<const PRETTY: bool>(
                &self,
                w: &mut $crate::codec::CodecWriter<'_, PRETTY>,
            ) -> ::core::result::Result<(), $crate::codec::CodecError> {
                w.__struct_empty();
                ::core::result::Result::Ok(())
            }
        }
        impl<$lt> $crate::codec::JsonDeserialize<$lt> for $Name<$lt> {
            #[inline(always)]
            fn json_deserialize(
                r: $crate::codec::CodecReader<'_, $lt, '_, '_>,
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
        }
    };
    // Empty struct (owned)
    (@impl [] [$de:lifetime] $Name:ident {}) => {
        impl $crate::codec::JsonSerialize for $Name {
            const MIN_JSON_BYTES: usize = 2;
            #[inline(always)]
            fn json_serialize<const PRETTY: bool>(
                &self,
                w: &mut $crate::codec::CodecWriter<'_, PRETTY>,
            ) -> ::core::result::Result<(), $crate::codec::CodecError> {
                w.__struct_empty();
                ::core::result::Result::Ok(())
            }
        }
        impl<$de> $crate::codec::JsonDeserialize<$de> for $Name {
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
        }
    };
    // Non-empty struct (with lifetime)
    (@impl [$lt:lifetime] [$de:lifetime] $Name:ident {
        $(#[$fm0:meta])* $fv0:vis $f0:ident : $t0:ty
        $(, $(#[$fm:meta])* $fv:vis $f:ident : $t:ty)* $(,)?
    }) => {
        impl<$lt> $crate::codec::JsonSerialize for $Name<$lt> {
            const MIN_JSON_BYTES: usize = 2
                + 4 + ::core::stringify!($f0).len() + <$t0 as $crate::codec::JsonSerialize>::MIN_JSON_BYTES
                $(+ 4 + ::core::stringify!($f).len() + <$t as $crate::codec::JsonSerialize>::MIN_JSON_BYTES)*;

            #[inline(always)]
            fn byte_hint(&self) -> usize {
                2 + 4 + ::core::stringify!($f0).len() + $crate::codec::JsonSerialize::byte_hint(&self.$f0)
                $(+ 4 + ::core::stringify!($f).len() + $crate::codec::JsonSerialize::byte_hint(&self.$f))*
            }

            #[inline(always)]
            fn json_serialize<const PRETTY: bool>(
                &self,
                w: &mut $crate::codec::CodecWriter<'_, PRETTY>,
            ) -> ::core::result::Result<(), $crate::codec::CodecError> {
                w.__struct_field_first(
                    ::core::concat!("{\"", ::core::stringify!($f0), "\":").as_bytes(),
                    ::core::concat!("\"", ::core::stringify!($f0), "\": ").as_bytes(),
                );
                <$t0 as $crate::codec::JsonSerialize>::json_serialize(&self.$f0, w)?;
                $(
                    w.__struct_field_next(
                        ::core::concat!(",\"", ::core::stringify!($f), "\":").as_bytes(),
                        ::core::concat!("\"", ::core::stringify!($f), "\": ").as_bytes(),
                    );
                    <$t as $crate::codec::JsonSerialize>::json_serialize(&self.$f, w)?;
                )*
                w.__struct_end();
                ::core::result::Result::Ok(())
            }
        }

        impl<$lt> $crate::codec::JsonDeserialize<$lt> for $Name<$lt> {
            #[inline(always)]
            #[allow(non_snake_case)]
            fn json_deserialize(
                r: $crate::codec::CodecReader<'_, $lt, '_, '_>,
            ) -> ::core::result::Result<Self, $crate::codec::CodecError> {
                $crate::__impl_derive_json!(@de_body [$lt] $Name ($f0 : $t0 $(, $f : $t)*) r)
            }
        }
    };
    // Non-empty struct (owned)
    (@impl [] [$de:lifetime] $Name:ident {
        $(#[$fm0:meta])* $fv0:vis $f0:ident : $t0:ty
        $(, $(#[$fm:meta])* $fv:vis $f:ident : $t:ty)* $(,)?
    }) => {
        impl $crate::codec::JsonSerialize for $Name {
            const MIN_JSON_BYTES: usize = 2
                + 4 + ::core::stringify!($f0).len() + <$t0 as $crate::codec::JsonSerialize>::MIN_JSON_BYTES
                $(+ 4 + ::core::stringify!($f).len() + <$t as $crate::codec::JsonSerialize>::MIN_JSON_BYTES)*;

            #[inline(always)]
            fn byte_hint(&self) -> usize {
                2 + 4 + ::core::stringify!($f0).len() + $crate::codec::JsonSerialize::byte_hint(&self.$f0)
                $(+ 4 + ::core::stringify!($f).len() + $crate::codec::JsonSerialize::byte_hint(&self.$f))*
            }

            #[inline(always)]
            fn json_serialize<const PRETTY: bool>(
                &self,
                w: &mut $crate::codec::CodecWriter<'_, PRETTY>,
            ) -> ::core::result::Result<(), $crate::codec::CodecError> {
                w.__struct_field_first(
                    ::core::concat!("{\"", ::core::stringify!($f0), "\":").as_bytes(),
                    ::core::concat!("\"", ::core::stringify!($f0), "\": ").as_bytes(),
                );
                <$t0 as $crate::codec::JsonSerialize>::json_serialize(&self.$f0, w)?;
                $(
                    w.__struct_field_next(
                        ::core::concat!(",\"", ::core::stringify!($f), "\":").as_bytes(),
                        ::core::concat!("\"", ::core::stringify!($f), "\": ").as_bytes(),
                    );
                    <$t as $crate::codec::JsonSerialize>::json_serialize(&self.$f, w)?;
                )*
                w.__struct_end();
                ::core::result::Result::Ok(())
            }
        }

        impl<$de> $crate::codec::JsonDeserialize<$de> for $Name {
            #[inline(always)]
            #[allow(non_snake_case)]
            fn json_deserialize(
                r: $crate::codec::CodecReader<'_, $de, '_, '_>,
            ) -> ::core::result::Result<Self, $crate::codec::CodecError> {
                $crate::__impl_derive_json!(@de_body [$de] $Name ($f0 : $t0 $(, $f : $t)*) r)
            }
        }
    };
    // Shared speculative fast-path + cold out-of-order fallback body
    (@de_body [$de:lifetime] $Name:ident ($f0:ident : $t0:ty $(, $f:ident : $t:ty)*) $r:ident) => {{
        let (mut __obj, __scratch) = $r.__begin_object()?;
        let mut $f0: ::core::option::Option<$t0> = ::core::option::Option::None;
        $(let mut $f: ::core::option::Option<$t> = ::core::option::Option::None;)*
        'fast: {
            $f0 = match __obj.__try_first(::core::concat!("\"", ::core::stringify!($f0), "\":").as_bytes()) {
                ::core::option::Option::Some(__v) => ::core::option::Option::Some(
                    <$t0 as $crate::codec::JsonDeserialize<$de>>::json_deserialize(
                        __v.__with_scratch(&mut *__scratch),
                    )?,
                ),
                ::core::option::Option::None => break 'fast,
            };
            $(
                $f = match __obj.__try_next(::core::concat!("\"", ::core::stringify!($f), "\":").as_bytes()) {
                    ::core::option::Option::Some(__v) => ::core::option::Option::Some(
                        <$t as $crate::codec::JsonDeserialize<$de>>::json_deserialize(
                            __v.__with_scratch(&mut *__scratch),
                        )?,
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
                ::core::stringify!($f0) => {
                    $f0 = ::core::option::Option::Some(
                        <$t0 as $crate::codec::JsonDeserialize<$de>>::json_deserialize(
                            __v.__with_scratch(&mut *__scratch),
                        )?,
                    );
                }
                $(
                    ::core::stringify!($f) => {
                        $f = ::core::option::Option::Some(
                            <$t as $crate::codec::JsonDeserialize<$de>>::json_deserialize(
                                __v.__with_scratch(&mut *__scratch),
                            )?,
                        );
                    }
                )*
                _ => __v.skip(),
            }
        }
        ::core::result::Result::Ok($Name {
            $f0: match $f0 {
                ::core::option::Option::Some(__val) => __val,
                ::core::option::Option::None => {
                    <$t0 as $crate::codec::JsonDeserialize<$de>>::json_missing(::core::stringify!($f0))?
                }
            },
            $(
                $f: match $f {
                    ::core::option::Option::Some(__val) => __val,
                    ::core::option::Option::None => {
                        <$t as $crate::codec::JsonDeserialize<$de>>::json_missing(::core::stringify!($f))?
                    }
                },
            )*
        })
    }};
}

/// Zero-dependency declarative macro generating ultra-fast [`JsonSerialize`] and
/// [`JsonDeserialize`] implementations without `syn`, `quote`, or `proc-macro2`.
///
/// Supports owned structs, zero-copy borrowing structs (`<'a>`), multiple struct definitions
/// in a single block, and `impl ExistingStruct { field: Type, ... }` blocks for pre-declared structs.
#[macro_export]
macro_rules! derive_json {
    () => {};
    (
        $(#[$meta:meta])*
        $vis:vis struct $Name:ident <$lt:lifetime> {
            $($fields:tt)*
        }
        $($rest:tt)*
    ) => {
        $(#[$meta])*
        $vis struct $Name<$lt> {
            $($fields)*
        }
        $crate::__impl_derive_json!(@impl [$lt] [$lt] $Name { $($fields)* });
        $crate::derive_json!($($rest)*);
    };
    (
        $(#[$meta:meta])*
        $vis:vis struct $Name:ident {
            $($fields:tt)*
        }
        $($rest:tt)*
    ) => {
        $(#[$meta])*
        $vis struct $Name {
            $($fields)*
        }
        $crate::__impl_derive_json!(@impl [] ['__de] $Name { $($fields)* });
        $crate::derive_json!($($rest)*);
    };
    (
        impl <$lt:lifetime> $Name:ident <$lt2:lifetime> {
            $($fields:tt)*
        }
        $($rest:tt)*
    ) => {
        $crate::__impl_derive_json!(@impl [$lt] [$lt] $Name { $($fields)* });
        $crate::derive_json!($($rest)*);
    };
    (
        impl $Name:ident {
            $($fields:tt)*
        }
        $($rest:tt)*
    ) => {
        $crate::__impl_derive_json!(@impl [] ['__de] $Name { $($fields)* });
        $crate::derive_json!($($rest)*);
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

        // Verify zero-copy pointer identity on `&str` and `Cow::Borrowed`!
        let base = fast_json.as_ptr() as usize;
        let end = base + fast_json.len();
        assert!((ord.symbol.as_ptr() as usize) >= base && (ord.symbol.as_ptr() as usize) < end);
        match &ord.note {
            Cow::Borrowed(s) => {
                assert!((s.as_ptr() as usize) >= base && (s.as_ptr() as usize) < end)
            }
            Cow::Owned(_) => panic!("expected Cow::Borrowed on clean string"),
        }

        // Exact compact roundtrip
        let encoded = to_string(&ord).unwrap();
        assert_eq!(encoded.as_bytes(), fast_json);

        // Pretty roundtrip (also exercises pretty fast-path key matching!)
        let pretty = to_string_pretty(&ord).unwrap();
        let from_pretty: Order<'_> = from_str(&pretty).unwrap();
        assert_eq!(from_pretty, ord);

        // Out-of-order + omitted `Option` + escaped `Cow` + unknown nested subtree + duplicate override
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

        // Empty object + unknown fields on EmptyObj
        assert_eq!(from_str::<EmptyObj>("{}").unwrap(), EmptyObj {});
        assert_eq!(from_str::<EmptyObj>("{   }").unwrap(), EmptyObj {});
        assert_eq!(
            from_str::<EmptyObj>(r#"{"skip":[1,{"a":2}]}"#).unwrap(),
            EmptyObj {}
        );
        assert_eq!(to_string(&EmptyObj {}).unwrap(), "{}");

        // Invalid trailing comma rejected cleanly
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

        // Non-finite float rejected per RFC 8259
        assert!(to_string(&f64::NAN).is_err());
        assert!(to_string(&alloc::vec![1.0, f64::INFINITY]).is_err());

        // RawJson & IgnoredAny & BTreeMap zero-copy
        let doc = br#"{"meta":{"v":1,"arr":[10,20]},"drop":[1,2,3]}"#;
        let map: BTreeMap<&str, RawJson<'_>> = from_slice(doc).unwrap();
        assert_eq!(map["meta"].get(), r#"{"v":1,"arr":[10,20]}"#);
        let skip_map: BTreeMap<&str, IgnoredAny> = from_slice(doc).unwrap();
        assert_eq!(skip_map.len(), 2);

        // Invalid UTF-8 rejected by fused Stage-1 validator
        let mut bad_utf8 = br#"{"a":"alpha"}"#.to_vec();
        bad_utf8[7] = 0xFF;
        assert!(from_slice::<BTreeMap<&str, &str>>(&bad_utf8).is_err());

        // JSONC comments + trailing commas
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
    }
}
