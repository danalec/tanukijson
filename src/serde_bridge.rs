// SPDX-License-Identifier: Apache-2.0

//! Optional zero-copy `serde` bridge (`features = ["serde"]`, `no_std + alloc` compatible).
//!
//! - **Deserialization** ([`from_str`], [`from_slice`], [`from_jsonc_str`]) streams directly over
//!   Stage-1 [`TokenOndemand`] without constructing a DOM `Arena`
//!   or [`Tape`](crate::Tape). Unescaped strings and object keys borrow `&'de str` zero-copy
//!   straight from the input slice; [`from_slice`] fuses Keiser-Lemire SIMD UTF-8 validation into
//!   Stage 1; and ignored fields skip entire nested subtrees via 4-way pipelined MLP token skipping.
//! - **Serialization** ([`to_string`], [`to_string_pretty`], [`to_vec`], [`to_vec_pretty`],
//!   and `std` `to_writer` / `to_writer_pretty`) streams directly into [`JsonWriter`]
//!   with runtime-dispatched AVX-512 / AVX2 / NEON / SWAR string escaping.
//!
//! ```rust
//! # extern crate alloc;
//! use alloc::collections::BTreeMap;
//! use tanukijson::serde::{from_slice, to_string};
//!
//! let raw = br#"{"fast":"zero-copy","nums":[1,2,3]}"#;
//! let parsed: BTreeMap<&str, serde::de::IgnoredAny> = from_slice(raw)?;
//! assert!(parsed.contains_key("fast") && parsed.contains_key("nums"));
//!
//! let encoded = to_string(&("tanuki", 42u64, true))?;
//! assert_eq!(encoded, r#"["tanuki",42,true]"#);
//! # Ok::<(), tanukijson::SerdeError>(())
//! ```

use crate::jsonc::strip_jsonc;
use crate::parser::JsonParseError;
use crate::pool::with_tls_scratch;
use crate::token_ondemand::{ArrayCursor, DecodedStr, ObjectCursor, TokenOndemand, TokenValue};
use crate::value::Number;
use crate::writer::{JsonWriter, NonFiniteFloatError};
use ::serde::de::{
    self, Deserialize, DeserializeOwned, DeserializeSeed, EnumAccess, MapAccess, SeqAccess,
    VariantAccess, Visitor,
};
use ::serde::ser::{
    self, Serialize, SerializeMap, SerializeSeq, SerializeStruct, SerializeStructVariant,
    SerializeTuple, SerializeTupleStruct, SerializeTupleVariant,
};
use alloc::{format, string::String, vec::Vec};
use core::fmt;

/// Error returned by [`tanukijson::serde`](self) serialization and deserialization operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SerdeError {
    message: String,
    line: usize,
    col: usize,
}

impl SerdeError {
    #[inline]
    fn msg(s: impl Into<String>) -> Self {
        Self {
            message: s.into(),
            line: 0,
            col: 0,
        }
    }

    /// Human-readable error message.
    #[inline]
    pub fn message(&self) -> &str {
        &self.message
    }

    /// 1-based source line (`0` for serialization errors without source coordinates).
    #[inline]
    pub fn line(&self) -> usize {
        self.line
    }

    /// 1-based source column (`0` for serialization errors without source coordinates).
    #[inline]
    pub fn col(&self) -> usize {
        self.col
    }
}

impl fmt::Display for SerdeError {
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

impl core::error::Error for SerdeError {}

impl From<JsonParseError> for SerdeError {
    #[inline]
    fn from(e: JsonParseError) -> Self {
        Self {
            message: e.message,
            line: e.line,
            col: e.col,
        }
    }
}

impl From<NonFiniteFloatError> for SerdeError {
    #[inline]
    fn from(e: NonFiniteFloatError) -> Self {
        Self::msg(format!("{e}"))
    }
}

impl de::Error for SerdeError {
    fn custom<T: fmt::Display>(msg: T) -> Self {
        Self::msg(format!("{msg}"))
    }
}

impl ser::Error for SerdeError {
    fn custom<T: fmt::Display>(msg: T) -> Self {
        Self::msg(format!("{msg}"))
    }
}

// ---------------------------------------------------------------------------
// Public Deserialization Entry Points
// ---------------------------------------------------------------------------

/// Deserialize an instance of `T` from a `&'de str` slice, borrowing `&'de str` fields zero-copy.
pub fn from_str<'de, T: Deserialize<'de>>(input: &'de str) -> Result<T, SerdeError> {
    let mut err_slot: Option<SerdeError> = None;
    let mut scratch_str = Vec::new();
    let res = with_tls_scratch(|sc| {
        TokenOndemand::with_scratch(input, sc, |od| {
            let root = od.root()?;
            match T::deserialize(ValueDeserializer {
                val: root,
                scratch: &mut scratch_str,
            }) {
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
        Ok(None) => Err(err_slot.unwrap_or_else(|| SerdeError::msg("deserialization failed"))),
        Err(e) => Err(SerdeError::from(e)),
    }
}

/// Deserialize an instance of `T` from raw UTF-8 `bytes` with fused Stage-1 SIMD UTF-8 validation,
/// borrowing `&'de str` fields zero-copy.
pub fn from_slice<'de, T: Deserialize<'de>>(bytes: &'de [u8]) -> Result<T, SerdeError> {
    let mut err_slot: Option<SerdeError> = None;
    let mut scratch_str = Vec::new();
    let res = with_tls_scratch(|sc| {
        TokenOndemand::with_bytes_scratch(bytes, sc, |od| {
            let root = od.root()?;
            match T::deserialize(ValueDeserializer {
                val: root,
                scratch: &mut scratch_str,
            }) {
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
        Ok(None) => Err(err_slot.unwrap_or_else(|| SerdeError::msg("deserialization failed"))),
        Err(e) => Err(SerdeError::from(e)),
    }
}

/// Strip JSONC comments, UTF-8 BOM, and trailing commas from `src` and deserialize into an owned `T`.
pub fn from_jsonc_str<T: DeserializeOwned>(src: &str) -> Result<T, SerdeError> {
    let plain = strip_jsonc(src)?;
    from_str(&plain)
}

// ---------------------------------------------------------------------------
// Public Serialization Entry Points
// ---------------------------------------------------------------------------

/// Serialize `value` as compact JSON into `out`.
#[inline]
pub fn to_vec_into<T: Serialize + ?Sized>(value: &T, out: &mut Vec<u8>) -> Result<(), SerdeError> {
    let mut w = JsonWriter::new(out);
    value.serialize(&mut w)
}

/// Serialize `value` as 2-space pretty-printed JSON into `out`.
#[inline]
pub fn to_vec_pretty_into<T: Serialize + ?Sized>(
    value: &T,
    out: &mut Vec<u8>,
) -> Result<(), SerdeError> {
    let mut w = JsonWriter::pretty(out);
    value.serialize(&mut w)
}

/// Serialize `value` as a compact JSON byte vector.
#[inline]
pub fn to_vec<T: Serialize + ?Sized>(value: &T) -> Result<Vec<u8>, SerdeError> {
    let mut out = Vec::with_capacity(128);
    to_vec_into(value, &mut out)?;
    Ok(out)
}

/// Serialize `value` as a 2-space pretty-printed JSON byte vector.
#[inline]
pub fn to_vec_pretty<T: Serialize + ?Sized>(value: &T) -> Result<Vec<u8>, SerdeError> {
    let mut out = Vec::with_capacity(128);
    to_vec_pretty_into(value, &mut out)?;
    Ok(out)
}

/// Serialize `value` as a compact JSON `String`.
#[inline]
pub fn to_string<T: Serialize + ?Sized>(value: &T) -> Result<String, SerdeError> {
    let bytes = to_vec(value)?;
    // SAFETY: `JsonWriter` only emits valid UTF-8 bytes.
    Ok(unsafe { String::from_utf8_unchecked(bytes) })
}

/// Serialize `value` as a 2-space pretty-printed JSON `String`.
#[inline]
pub fn to_string_pretty<T: Serialize + ?Sized>(value: &T) -> Result<String, SerdeError> {
    let bytes = to_vec_pretty(value)?;
    // SAFETY: `JsonWriter` only emits valid UTF-8 bytes.
    Ok(unsafe { String::from_utf8_unchecked(bytes) })
}

/// Serialize `value` as compact JSON into any [`std::io::Write`] sink.
#[cfg(feature = "std")]
#[cfg_attr(docsrs, doc(cfg(feature = "std")))]
pub fn to_writer<W: std::io::Write, T: Serialize + ?Sized>(
    mut writer: W,
    value: &T,
) -> Result<(), SerdeError> {
    let bytes = to_vec(value)?;
    writer
        .write_all(&bytes)
        .map_err(|e| SerdeError::msg(format!("I/O write error: {e}")))
}

/// Serialize `value` as 2-space pretty-printed JSON into any [`std::io::Write`] sink.
#[cfg(feature = "std")]
#[cfg_attr(docsrs, doc(cfg(feature = "std")))]
pub fn to_writer_pretty<W: std::io::Write, T: Serialize + ?Sized>(
    mut writer: W,
    value: &T,
) -> Result<(), SerdeError> {
    let bytes = to_vec_pretty(value)?;
    writer
        .write_all(&bytes)
        .map_err(|e| SerdeError::msg(format!("I/O write error: {e}")))
}

// ---------------------------------------------------------------------------
// Zero-Copy ValueDeserializer over TokenOndemand
// ---------------------------------------------------------------------------

struct ValueDeserializer<'c, 'de, 's, 'b> {
    val: TokenValue<'c, 'de, 's>,
    scratch: &'b mut Vec<u8>,
}

impl<'c, 'de, 's, 'b> ValueDeserializer<'c, 'de, 's, 'b> {
    #[inline]
    fn parse_signed<T: TryFrom<i64>>(self, expected: &'static str) -> Result<T, SerdeError> {
        let n = self
            .val
            .as_i64()?
            .ok_or_else(|| SerdeError::msg(expected))?;
        T::try_from(n).map_err(|_| SerdeError::msg("integer out of target range"))
    }

    #[inline]
    fn parse_unsigned<T: TryFrom<u64>>(self, expected: &'static str) -> Result<T, SerdeError> {
        let n = self
            .val
            .as_u64()?
            .ok_or_else(|| SerdeError::msg(expected))?;
        T::try_from(n).map_err(|_| SerdeError::msg("unsigned integer out of target range"))
    }

    #[inline]
    fn visit_decoded_str<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, SerdeError> {
        match self.val.decode_str_ref(self.scratch)? {
            Some(DecodedStr::Borrowed(s)) => visitor.visit_borrowed_str(s),
            Some(DecodedStr::Unescaped(s)) => visitor.visit_str(s),
            None => Err(SerdeError::msg("expected JSON string")),
        }
    }
}

impl<'de> de::Deserializer<'de> for ValueDeserializer<'_, 'de, '_, '_> {
    type Error = SerdeError;

    fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        match self.val.peek_byte()? {
            b'n' => {
                self.val.expect_null()?;
                visitor.visit_unit()
            }
            b't' | b'f' => {
                let b = self
                    .val
                    .as_bool()?
                    .ok_or_else(|| SerdeError::msg("expected boolean"))?;
                visitor.visit_bool(b)
            }
            b'"' => self.visit_decoded_str(visitor),
            b'[' => self.deserialize_seq(visitor),
            b'{' => self.deserialize_map(visitor),
            b'-' | b'0'..=b'9' => match self.val.into_number()? {
                Some(Number::I64(i)) if i >= 0 => visitor.visit_u64(i as u64),
                Some(Number::I64(i)) => visitor.visit_i64(i),
                Some(Number::U64(u)) => visitor.visit_u64(u),
                Some(Number::F64(f)) => visitor.visit_f64(f),
                None => Err(SerdeError::msg("expected JSON number")),
            },
            _ => Err(SerdeError::msg("expected JSON value")),
        }
    }

    fn deserialize_bool<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        let b = self
            .val
            .as_bool()?
            .ok_or_else(|| SerdeError::msg("expected JSON boolean"))?;
        visitor.visit_bool(b)
    }

    fn deserialize_i8<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        visitor.visit_i8(self.parse_signed("expected signed integer")?)
    }

    fn deserialize_i16<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        visitor.visit_i16(self.parse_signed("expected signed integer")?)
    }

    fn deserialize_i32<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        visitor.visit_i32(self.parse_signed("expected signed integer")?)
    }

    fn deserialize_i64<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        let n = self
            .val
            .as_i64()?
            .ok_or_else(|| SerdeError::msg("expected 64-bit signed integer"))?;
        visitor.visit_i64(n)
    }

    fn deserialize_i128<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        let raw = self.val.raw_value_slice()?;
        let n: i128 = raw
            .parse()
            .map_err(|_| SerdeError::msg("expected 128-bit signed integer"))?;
        visitor.visit_i128(n)
    }

    fn deserialize_u8<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        visitor.visit_u8(self.parse_unsigned("expected unsigned integer")?)
    }

    fn deserialize_u16<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        visitor.visit_u16(self.parse_unsigned("expected unsigned integer")?)
    }

    fn deserialize_u32<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        visitor.visit_u32(self.parse_unsigned("expected unsigned integer")?)
    }

    fn deserialize_u64<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        let n = self
            .val
            .as_u64()?
            .ok_or_else(|| SerdeError::msg("expected 64-bit unsigned integer"))?;
        visitor.visit_u64(n)
    }

    fn deserialize_u128<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        let raw = self.val.raw_value_slice()?;
        let n: u128 = raw
            .parse()
            .map_err(|_| SerdeError::msg("expected 128-bit unsigned integer"))?;
        visitor.visit_u128(n)
    }

    fn deserialize_f32<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        let f = self
            .val
            .as_f64()?
            .ok_or_else(|| SerdeError::msg("expected floating-point number"))?;
        visitor.visit_f32(f as f32)
    }

    fn deserialize_f64<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        let f = self
            .val
            .as_f64()?
            .ok_or_else(|| SerdeError::msg("expected floating-point number"))?;
        visitor.visit_f64(f)
    }

    fn deserialize_char<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        let s_ref = match self.val.decode_str_ref(self.scratch)? {
            Some(DecodedStr::Borrowed(s)) => s,
            Some(DecodedStr::Unescaped(s)) => s,
            None => return Err(SerdeError::msg("expected single-character JSON string")),
        };
        let mut chars = s_ref.chars();
        let ch = chars
            .next()
            .ok_or_else(|| SerdeError::msg("expected single character, got empty string"))?;
        if chars.next().is_some() {
            return Err(SerdeError::msg(
                "expected single character, got multi-char string",
            ));
        }
        visitor.visit_char(ch)
    }

    fn deserialize_str<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        self.visit_decoded_str(visitor)
    }

    fn deserialize_string<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        self.visit_decoded_str(visitor)
    }

    fn deserialize_bytes<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        if self.val.peek_byte()? == b'"' {
            match self.val.decode_str_ref(self.scratch)? {
                Some(DecodedStr::Borrowed(s)) => visitor.visit_borrowed_bytes(s.as_bytes()),
                Some(DecodedStr::Unescaped(s)) => visitor.visit_bytes(s.as_bytes()),
                None => Err(SerdeError::msg("expected string or byte array")),
            }
        } else {
            self.deserialize_seq(visitor)
        }
    }

    fn deserialize_byte_buf<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        self.deserialize_bytes(visitor)
    }

    fn deserialize_option<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        if self.val.peek_byte()? == b'n' {
            self.val.expect_null()?;
            visitor.visit_none()
        } else {
            visitor.visit_some(self)
        }
    }

    fn deserialize_unit<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        self.val.expect_null()?;
        visitor.visit_unit()
    }

    fn deserialize_unit_struct<V: Visitor<'de>>(
        self,
        _name: &'static str,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        self.deserialize_unit(visitor)
    }

    fn deserialize_newtype_struct<V: Visitor<'de>>(
        self,
        _name: &'static str,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        visitor.visit_newtype_struct(self)
    }

    fn deserialize_seq<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        let mut arr = self.val.array()?;
        let out = visitor.visit_seq(SeqReader {
            arr: &mut arr,
            scratch: self.scratch,
        })?;
        if arr.next_value()?.is_some() {
            return Err(SerdeError::msg("trailing elements in JSON array"));
        }
        Ok(out)
    }

    fn deserialize_tuple<V: Visitor<'de>>(
        self,
        _len: usize,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        self.deserialize_seq(visitor)
    }

    fn deserialize_tuple_struct<V: Visitor<'de>>(
        self,
        _name: &'static str,
        _len: usize,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        self.deserialize_seq(visitor)
    }

    fn deserialize_map<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        let mut obj = self.val.object()?;
        let mut key_buf = Vec::new();
        let out = visitor.visit_map(MapReader {
            obj: &mut obj,
            key_buf: &mut key_buf,
            val_scratch: self.scratch,
        })?;
        obj.finish()?;
        Ok(out)
    }

    fn deserialize_struct<V: Visitor<'de>>(
        self,
        _name: &'static str,
        _fields: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        if self.val.peek_byte()? == b'[' {
            self.deserialize_seq(visitor)
        } else {
            self.deserialize_map(visitor)
        }
    }

    fn deserialize_enum<V: Visitor<'de>>(
        self,
        _name: &'static str,
        _variants: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        match self.val.peek_byte()? {
            b'"' => {
                let decoded = self
                    .val
                    .decode_str_ref(self.scratch)?
                    .ok_or_else(|| SerdeError::msg("expected enum variant string"))?;
                visitor.visit_enum(UnitVariantReader { decoded })
            }
            b'{' => {
                let mut obj = self.val.object()?;
                let mut key_buf = Vec::new();
                let out = visitor.visit_enum(EnumReader {
                    obj: &mut obj,
                    key_buf: &mut key_buf,
                    val_scratch: self.scratch,
                })?;
                if obj.next_key_only(&mut key_buf)?.is_some() {
                    return Err(SerdeError::msg(
                        "expected single-key object for externally tagged enum",
                    ));
                }
                obj.finish()?;
                Ok(out)
            }
            _ => Err(SerdeError::msg(
                "expected string or single-key object for enum",
            )),
        }
    }

    fn deserialize_identifier<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        self.visit_decoded_str(visitor)
    }

    fn deserialize_ignored_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        let _ = self.val.raw_value_slice()?;
        visitor.visit_unit()
    }
}

struct SeqReader<'r, 'c, 'de, 's, 'b> {
    arr: &'r mut ArrayCursor<'c, 'de, 's>,
    scratch: &'b mut Vec<u8>,
}

impl<'de> SeqAccess<'de> for SeqReader<'_, '_, 'de, '_, '_> {
    type Error = SerdeError;

    fn next_element_seed<T: DeserializeSeed<'de>>(
        &mut self,
        seed: T,
    ) -> Result<Option<T::Value>, Self::Error> {
        let Some(val) = self.arr.next_value()? else {
            return Ok(None);
        };
        seed.deserialize(ValueDeserializer {
            val,
            scratch: self.scratch,
        })
        .map(Some)
    }
}

struct KeyDeserializer<'de, 'b> {
    decoded: DecodedStr<'de, 'b>,
}

macro_rules! forward_parsed_key_int {
    ($($method:ident => $visit:ident : $ty:ty),* $(,)?) => {
        $(
            fn $method<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
                let s = match self.decoded {
                    DecodedStr::Borrowed(s) | DecodedStr::Unescaped(s) => s,
                };
                let n: $ty = s
                    .parse()
                    .map_err(|_| SerdeError::msg("invalid integer map key"))?;
                visitor.$visit(n)
            }
        )*
    };
}

impl<'de> de::Deserializer<'de> for KeyDeserializer<'de, '_> {
    type Error = SerdeError;

    fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        match self.decoded {
            DecodedStr::Borrowed(s) => visitor.visit_borrowed_str(s),
            DecodedStr::Unescaped(s) => visitor.visit_str(s),
        }
    }

    fn deserialize_bool<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        let s = match self.decoded {
            DecodedStr::Borrowed(s) | DecodedStr::Unescaped(s) => s,
        };
        match s {
            "true" => visitor.visit_bool(true),
            "false" => visitor.visit_bool(false),
            _ => Err(SerdeError::msg("invalid boolean map key")),
        }
    }

    forward_parsed_key_int!(
        deserialize_i8 => visit_i8: i8,
        deserialize_i16 => visit_i16: i16,
        deserialize_i32 => visit_i32: i32,
        deserialize_i64 => visit_i64: i64,
        deserialize_i128 => visit_i128: i128,
        deserialize_u8 => visit_u8: u8,
        deserialize_u16 => visit_u16: u16,
        deserialize_u32 => visit_u32: u32,
        deserialize_u64 => visit_u64: u64,
        deserialize_u128 => visit_u128: u128,
        deserialize_f32 => visit_f32: f32,
        deserialize_f64 => visit_f64: f64,
    );

    fn deserialize_option<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        visitor.visit_some(self)
    }

    fn deserialize_newtype_struct<V: Visitor<'de>>(
        self,
        _name: &'static str,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        visitor.visit_newtype_struct(self)
    }

    fn deserialize_enum<V: Visitor<'de>>(
        self,
        _name: &'static str,
        _variants: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        visitor.visit_enum(UnitVariantReader {
            decoded: self.decoded,
        })
    }

    ::serde::forward_to_deserialize_any! {
        char str string bytes byte_buf unit unit_struct seq tuple
        tuple_struct map struct identifier ignored_any
    }
}

struct MapReader<'r, 'c, 'de, 's, 'k, 'b> {
    obj: &'r mut ObjectCursor<'c, 'de, 's>,
    key_buf: &'k mut Vec<u8>,
    val_scratch: &'b mut Vec<u8>,
}

impl<'de> MapAccess<'de> for MapReader<'_, '_, 'de, '_, '_, '_> {
    type Error = SerdeError;

    fn next_key_seed<K: DeserializeSeed<'de>>(
        &mut self,
        seed: K,
    ) -> Result<Option<K::Value>, Self::Error> {
        let Some(decoded) = self.obj.next_key_only(self.key_buf)? else {
            return Ok(None);
        };
        seed.deserialize(KeyDeserializer { decoded }).map(Some)
    }

    fn next_value_seed<V: DeserializeSeed<'de>>(
        &mut self,
        seed: V,
    ) -> Result<V::Value, Self::Error> {
        let val = self.obj.current_value();
        seed.deserialize(ValueDeserializer {
            val,
            scratch: self.val_scratch,
        })
    }
}

struct UnitVariantReader<'de, 'b> {
    decoded: DecodedStr<'de, 'b>,
}

impl<'de, 'b> EnumAccess<'de> for UnitVariantReader<'de, 'b> {
    type Error = SerdeError;
    type Variant = UnitOnlyVariant;

    fn variant_seed<V: DeserializeSeed<'de>>(
        self,
        seed: V,
    ) -> Result<(V::Value, Self::Variant), Self::Error> {
        let v = seed.deserialize(KeyDeserializer {
            decoded: self.decoded,
        })?;
        Ok((v, UnitOnlyVariant))
    }
}

struct UnitOnlyVariant;

impl<'de> VariantAccess<'de> for UnitOnlyVariant {
    type Error = SerdeError;

    fn unit_variant(self) -> Result<(), Self::Error> {
        Ok(())
    }

    fn newtype_variant_seed<T: DeserializeSeed<'de>>(
        self,
        _seed: T,
    ) -> Result<T::Value, Self::Error> {
        Err(de::Error::invalid_type(
            de::Unexpected::UnitVariant,
            &"newtype variant",
        ))
    }

    fn tuple_variant<V: Visitor<'de>>(
        self,
        _len: usize,
        _visitor: V,
    ) -> Result<V::Value, Self::Error> {
        Err(de::Error::invalid_type(
            de::Unexpected::UnitVariant,
            &"tuple variant",
        ))
    }

    fn struct_variant<V: Visitor<'de>>(
        self,
        _fields: &'static [&'static str],
        _visitor: V,
    ) -> Result<V::Value, Self::Error> {
        Err(de::Error::invalid_type(
            de::Unexpected::UnitVariant,
            &"struct variant",
        ))
    }
}

struct EnumReader<'r, 'c, 'de, 's, 'k, 'b> {
    obj: &'r mut ObjectCursor<'c, 'de, 's>,
    key_buf: &'k mut Vec<u8>,
    val_scratch: &'b mut Vec<u8>,
}

impl<'r, 'c, 'de, 's, 'k, 'b> EnumAccess<'de> for EnumReader<'r, 'c, 'de, 's, 'k, 'b> {
    type Error = SerdeError;
    type Variant = Self;

    fn variant_seed<V: DeserializeSeed<'de>>(
        self,
        seed: V,
    ) -> Result<(V::Value, Self::Variant), Self::Error> {
        let decoded = self
            .obj
            .next_key_only(self.key_buf)?
            .ok_or_else(|| SerdeError::msg("expected enum variant key in object"))?;
        let tag = seed.deserialize(KeyDeserializer { decoded })?;
        Ok((tag, self))
    }
}

impl<'de> VariantAccess<'de> for EnumReader<'_, '_, 'de, '_, '_, '_> {
    type Error = SerdeError;

    fn unit_variant(self) -> Result<(), Self::Error> {
        de::Deserialize::deserialize(ValueDeserializer {
            val: self.obj.current_value(),
            scratch: self.val_scratch,
        })
    }

    fn newtype_variant_seed<T: DeserializeSeed<'de>>(
        self,
        seed: T,
    ) -> Result<T::Value, Self::Error> {
        seed.deserialize(ValueDeserializer {
            val: self.obj.current_value(),
            scratch: self.val_scratch,
        })
    }

    fn tuple_variant<V: Visitor<'de>>(
        self,
        _len: usize,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        de::Deserializer::deserialize_seq(
            ValueDeserializer {
                val: self.obj.current_value(),
                scratch: self.val_scratch,
            },
            visitor,
        )
    }

    fn struct_variant<V: Visitor<'de>>(
        self,
        fields: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        de::Deserializer::deserialize_struct(
            ValueDeserializer {
                val: self.obj.current_value(),
                scratch: self.val_scratch,
            },
            "",
            fields,
            visitor,
        )
    }
}

// ---------------------------------------------------------------------------
// Streaming serde::Serializer directly over JsonWriter
// ---------------------------------------------------------------------------

impl<'w, 'a> ser::Serializer for &'w mut JsonWriter<'a> {
    type Ok = ();
    type Error = SerdeError;
    type SerializeSeq = SeqWriter<'w, 'a>;
    type SerializeTuple = SeqWriter<'w, 'a>;
    type SerializeTupleStruct = SeqWriter<'w, 'a>;
    type SerializeTupleVariant = VariantSeqWriter<'w, 'a>;
    type SerializeMap = MapWriter<'w, 'a>;
    type SerializeStruct = MapWriter<'w, 'a>;
    type SerializeStructVariant = VariantMapWriter<'w, 'a>;

    #[inline]
    fn serialize_bool(self, v: bool) -> Result<(), Self::Error> {
        self.value_bool(v);
        Ok(())
    }

    #[inline]
    fn serialize_i8(self, v: i8) -> Result<(), Self::Error> {
        self.value_i64(i64::from(v));
        Ok(())
    }

    #[inline]
    fn serialize_i16(self, v: i16) -> Result<(), Self::Error> {
        self.value_i64(i64::from(v));
        Ok(())
    }

    #[inline]
    fn serialize_i32(self, v: i32) -> Result<(), Self::Error> {
        self.value_i64(i64::from(v));
        Ok(())
    }

    #[inline]
    fn serialize_i64(self, v: i64) -> Result<(), Self::Error> {
        self.value_i64(v);
        Ok(())
    }

    #[inline]
    fn serialize_i128(self, v: i128) -> Result<(), Self::Error> {
        self.value_i128(v);
        Ok(())
    }

    #[inline]
    fn serialize_u8(self, v: u8) -> Result<(), Self::Error> {
        self.value_u64(u64::from(v));
        Ok(())
    }

    #[inline]
    fn serialize_u16(self, v: u16) -> Result<(), Self::Error> {
        self.value_u64(u64::from(v));
        Ok(())
    }

    #[inline]
    fn serialize_u32(self, v: u32) -> Result<(), Self::Error> {
        self.value_u64(u64::from(v));
        Ok(())
    }

    #[inline]
    fn serialize_u64(self, v: u64) -> Result<(), Self::Error> {
        self.value_u64(v);
        Ok(())
    }

    #[inline]
    fn serialize_u128(self, v: u128) -> Result<(), Self::Error> {
        self.value_u128(v);
        Ok(())
    }

    #[inline]
    fn serialize_f32(self, v: f32) -> Result<(), Self::Error> {
        self.value_f64(f64::from(v));
        Ok(())
    }

    #[inline]
    fn serialize_f64(self, v: f64) -> Result<(), Self::Error> {
        self.value_f64(v);
        Ok(())
    }

    #[inline]
    fn serialize_char(self, v: char) -> Result<(), Self::Error> {
        let mut buf = [0u8; 4];
        self.value_str(v.encode_utf8(&mut buf));
        Ok(())
    }

    #[inline]
    fn serialize_str(self, v: &str) -> Result<(), Self::Error> {
        self.value_str(v);
        Ok(())
    }

    fn serialize_bytes(self, v: &[u8]) -> Result<(), Self::Error> {
        self.begin_array();
        for &b in v {
            self.value_u64(u64::from(b));
        }
        self.end_array();
        Ok(())
    }

    #[inline]
    fn serialize_none(self) -> Result<(), Self::Error> {
        self.value_null();
        Ok(())
    }

    #[inline]
    fn serialize_some<T: Serialize + ?Sized>(self, value: &T) -> Result<(), Self::Error> {
        value.serialize(self)
    }

    #[inline]
    fn serialize_unit(self) -> Result<(), Self::Error> {
        self.value_null();
        Ok(())
    }

    #[inline]
    fn serialize_unit_struct(self, _name: &'static str) -> Result<(), Self::Error> {
        self.value_null();
        Ok(())
    }

    #[inline]
    fn serialize_unit_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
    ) -> Result<(), Self::Error> {
        self.value_str(variant);
        Ok(())
    }

    #[inline]
    fn serialize_newtype_struct<T: Serialize + ?Sized>(
        self,
        _name: &'static str,
        value: &T,
    ) -> Result<(), Self::Error> {
        value.serialize(self)
    }

    fn serialize_newtype_variant<T: Serialize + ?Sized>(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
        value: &T,
    ) -> Result<(), Self::Error> {
        self.begin_object();
        self.key(variant);
        value.serialize(&mut *self)?;
        self.end_object();
        Ok(())
    }

    #[inline]
    fn serialize_seq(self, _len: Option<usize>) -> Result<Self::SerializeSeq, Self::Error> {
        self.begin_array();
        Ok(SeqWriter { w: self })
    }

    #[inline]
    fn serialize_tuple(self, _len: usize) -> Result<Self::SerializeTuple, Self::Error> {
        self.begin_array();
        Ok(SeqWriter { w: self })
    }

    #[inline]
    fn serialize_tuple_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeTupleStruct, Self::Error> {
        self.begin_array();
        Ok(SeqWriter { w: self })
    }

    fn serialize_tuple_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeTupleVariant, Self::Error> {
        self.begin_object();
        self.key(variant);
        self.begin_array();
        Ok(VariantSeqWriter { w: self })
    }

    #[inline]
    fn serialize_map(self, _len: Option<usize>) -> Result<Self::SerializeMap, Self::Error> {
        self.begin_object();
        Ok(MapWriter { w: self })
    }

    #[inline]
    fn serialize_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStruct, Self::Error> {
        self.begin_object();
        Ok(MapWriter { w: self })
    }

    fn serialize_struct_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStructVariant, Self::Error> {
        self.begin_object();
        self.key(variant);
        self.begin_object();
        Ok(VariantMapWriter { w: self })
    }
}

#[doc(hidden)]
pub struct SeqWriter<'w, 'a> {
    w: &'w mut JsonWriter<'a>,
}

impl SerializeSeq for SeqWriter<'_, '_> {
    type Ok = ();
    type Error = SerdeError;

    #[inline]
    fn serialize_element<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Self::Error> {
        value.serialize(&mut *self.w)
    }

    #[inline]
    fn end(self) -> Result<(), Self::Error> {
        self.w.end_array();
        Ok(())
    }
}

impl SerializeTuple for SeqWriter<'_, '_> {
    type Ok = ();
    type Error = SerdeError;

    #[inline]
    fn serialize_element<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Self::Error> {
        value.serialize(&mut *self.w)
    }

    #[inline]
    fn end(self) -> Result<(), Self::Error> {
        self.w.end_array();
        Ok(())
    }
}

impl SerializeTupleStruct for SeqWriter<'_, '_> {
    type Ok = ();
    type Error = SerdeError;

    #[inline]
    fn serialize_field<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Self::Error> {
        value.serialize(&mut *self.w)
    }

    #[inline]
    fn end(self) -> Result<(), Self::Error> {
        self.w.end_array();
        Ok(())
    }
}

#[doc(hidden)]
pub struct VariantSeqWriter<'w, 'a> {
    w: &'w mut JsonWriter<'a>,
}

impl SerializeTupleVariant for VariantSeqWriter<'_, '_> {
    type Ok = ();
    type Error = SerdeError;

    #[inline]
    fn serialize_field<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Self::Error> {
        value.serialize(&mut *self.w)
    }

    #[inline]
    fn end(self) -> Result<(), Self::Error> {
        self.w.end_array();
        self.w.end_object();
        Ok(())
    }
}

#[doc(hidden)]
pub struct MapWriter<'w, 'a> {
    w: &'w mut JsonWriter<'a>,
}

impl SerializeMap for MapWriter<'_, '_> {
    type Ok = ();
    type Error = SerdeError;

    #[inline]
    fn serialize_key<T: Serialize + ?Sized>(&mut self, key: &T) -> Result<(), Self::Error> {
        key.serialize(MapKeySerializer { w: &mut *self.w })
    }

    #[inline]
    fn serialize_value<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Self::Error> {
        value.serialize(&mut *self.w)
    }

    #[inline]
    fn end(self) -> Result<(), Self::Error> {
        self.w.end_object();
        Ok(())
    }
}

impl SerializeStruct for MapWriter<'_, '_> {
    type Ok = ();
    type Error = SerdeError;

    #[inline]
    fn serialize_field<T: Serialize + ?Sized>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), Self::Error> {
        self.w.key(key);
        value.serialize(&mut *self.w)
    }

    #[inline]
    fn end(self) -> Result<(), Self::Error> {
        self.w.end_object();
        Ok(())
    }
}

#[doc(hidden)]
pub struct VariantMapWriter<'w, 'a> {
    w: &'w mut JsonWriter<'a>,
}

impl SerializeStructVariant for VariantMapWriter<'_, '_> {
    type Ok = ();
    type Error = SerdeError;

    #[inline]
    fn serialize_field<T: Serialize + ?Sized>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), Self::Error> {
        self.w.key(key);
        value.serialize(&mut *self.w)
    }

    #[inline]
    fn end(self) -> Result<(), Self::Error> {
        self.w.end_object();
        self.w.end_object();
        Ok(())
    }
}

struct MapKeySerializer<'w, 'a> {
    w: &'w mut JsonWriter<'a>,
}

impl ser::Serializer for MapKeySerializer<'_, '_> {
    type Ok = ();
    type Error = SerdeError;
    type SerializeSeq = ser::Impossible<(), SerdeError>;
    type SerializeTuple = ser::Impossible<(), SerdeError>;
    type SerializeTupleStruct = ser::Impossible<(), SerdeError>;
    type SerializeTupleVariant = ser::Impossible<(), SerdeError>;
    type SerializeMap = ser::Impossible<(), SerdeError>;
    type SerializeStruct = ser::Impossible<(), SerdeError>;
    type SerializeStructVariant = ser::Impossible<(), SerdeError>;

    #[inline]
    fn serialize_str(self, v: &str) -> Result<(), Self::Error> {
        self.w.key(v);
        Ok(())
    }

    #[inline]
    fn serialize_char(self, v: char) -> Result<(), Self::Error> {
        let mut buf = [0u8; 4];
        self.w.key(v.encode_utf8(&mut buf));
        Ok(())
    }

    #[inline]
    fn serialize_unit_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
    ) -> Result<(), Self::Error> {
        self.w.key(variant);
        Ok(())
    }

    #[inline]
    fn serialize_newtype_struct<T: Serialize + ?Sized>(
        self,
        _name: &'static str,
        value: &T,
    ) -> Result<(), Self::Error> {
        value.serialize(self)
    }

    fn serialize_bool(self, v: bool) -> Result<(), Self::Error> {
        self.w.key(if v { "true" } else { "false" });
        Ok(())
    }

    fn serialize_i8(self, v: i8) -> Result<(), Self::Error> {
        self.w.key(&format!("{v}"));
        Ok(())
    }

    fn serialize_i16(self, v: i16) -> Result<(), Self::Error> {
        self.w.key(&format!("{v}"));
        Ok(())
    }

    fn serialize_i32(self, v: i32) -> Result<(), Self::Error> {
        self.w.key(&format!("{v}"));
        Ok(())
    }

    fn serialize_i64(self, v: i64) -> Result<(), Self::Error> {
        self.w.key(&format!("{v}"));
        Ok(())
    }

    fn serialize_i128(self, v: i128) -> Result<(), Self::Error> {
        self.w.key(&format!("{v}"));
        Ok(())
    }

    fn serialize_u8(self, v: u8) -> Result<(), Self::Error> {
        self.w.key(&format!("{v}"));
        Ok(())
    }

    fn serialize_u16(self, v: u16) -> Result<(), Self::Error> {
        self.w.key(&format!("{v}"));
        Ok(())
    }

    fn serialize_u32(self, v: u32) -> Result<(), Self::Error> {
        self.w.key(&format!("{v}"));
        Ok(())
    }

    fn serialize_u64(self, v: u64) -> Result<(), Self::Error> {
        self.w.key(&format!("{v}"));
        Ok(())
    }

    fn serialize_u128(self, v: u128) -> Result<(), Self::Error> {
        self.w.key(&format!("{v}"));
        Ok(())
    }

    fn serialize_f32(self, _v: f32) -> Result<(), Self::Error> {
        Err(SerdeError::msg("float map key is not supported in JSON"))
    }

    fn serialize_f64(self, _v: f64) -> Result<(), Self::Error> {
        Err(SerdeError::msg("float map key is not supported in JSON"))
    }

    fn serialize_bytes(self, _v: &[u8]) -> Result<(), Self::Error> {
        Err(SerdeError::msg("key must be a string"))
    }

    fn serialize_none(self) -> Result<(), Self::Error> {
        Err(SerdeError::msg("key must be a string"))
    }

    fn serialize_some<T: Serialize + ?Sized>(self, value: &T) -> Result<(), Self::Error> {
        value.serialize(self)
    }

    fn serialize_unit(self) -> Result<(), Self::Error> {
        Err(SerdeError::msg("key must be a string"))
    }

    fn serialize_unit_struct(self, _name: &'static str) -> Result<(), Self::Error> {
        Err(SerdeError::msg("key must be a string"))
    }

    fn serialize_newtype_variant<T: Serialize + ?Sized>(
        self,
        _name: &'static str,
        _variant_index: u32,
        _variant: &'static str,
        _value: &T,
    ) -> Result<(), Self::Error> {
        Err(SerdeError::msg("key must be a string"))
    }

    fn serialize_seq(self, _len: Option<usize>) -> Result<Self::SerializeSeq, Self::Error> {
        Err(SerdeError::msg("key must be a string"))
    }

    fn serialize_tuple(self, _len: usize) -> Result<Self::SerializeTuple, Self::Error> {
        Err(SerdeError::msg("key must be a string"))
    }

    fn serialize_tuple_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeTupleStruct, Self::Error> {
        Err(SerdeError::msg("key must be a string"))
    }

    fn serialize_tuple_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        _variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeTupleVariant, Self::Error> {
        Err(SerdeError::msg("key must be a string"))
    }

    fn serialize_map(self, _len: Option<usize>) -> Result<Self::SerializeMap, Self::Error> {
        Err(SerdeError::msg("key must be a string"))
    }

    fn serialize_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStruct, Self::Error> {
        Err(SerdeError::msg("key must be a string"))
    }

    fn serialize_struct_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        _variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStructVariant, Self::Error> {
        Err(SerdeError::msg("key must be a string"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ::serde::de::IgnoredAny;
    use alloc::collections::BTreeMap;

    #[test]
    fn zero_copy_borrowed_str_and_map_keys_and_slice_utf8() {
        let raw = r#"{"service":"tanukijson","region":"sa-east-1","escaped":"a\"b"}"#;
        let map: BTreeMap<&str, String> = from_str(raw).unwrap();
        // Verify zero-copy pointer identity on unescaped keys!
        for &k in map.keys() {
            let k_addr = k.as_ptr() as usize;
            let raw_addr = raw.as_ptr() as usize;
            assert!(
                k_addr >= raw_addr && k_addr < raw_addr + raw.len(),
                "expected zero-copy key borrow into input slice"
            );
        }
        assert_eq!(map.get("escaped").map(String::as_str), Some("a\"b"));

        // Pure zero-copy `&str` values from raw `&[u8]` with fused SIMD UTF-8 validation!
        let clean = br#"{"a":"alpha","b":"beta"}"#;
        let borrowed: BTreeMap<&str, &str> = from_slice(clean).unwrap();
        assert_eq!(borrowed.get("a"), Some(&"alpha"));
        assert_eq!(borrowed.get("b"), Some(&"beta"));
        let v_ptr = borrowed["a"].as_ptr() as usize;
        assert!(
            v_ptr >= (clean.as_ptr() as usize) && v_ptr < (clean.as_ptr() as usize) + clean.len()
        );

        // Invalid UTF-8 in `from_slice` is rejected by fused Stage-1 validator
        let mut bad_utf8 = clean.to_vec();
        bad_utf8[7] = 0xFF;
        assert!(from_slice::<BTreeMap<&str, &str>>(&bad_utf8).is_err());
    }

    #[test]
    fn numbers_tuples_options_ignored_any_and_jsonc() {
        type Complex = (
            Option<i64>,
            Option<u64>,
            f64,
            bool,
            char,
            Vec<i32>,
            i128,
            u128,
        );
        let val: Complex = (
            None,
            Some(u64::MAX),
            2.5,
            true,
            '🦝',
            alloc::vec![-10, 0, 20],
            i128::MIN,
            u128::MAX,
        );
        let json = to_string(&val).unwrap();
        let roundtrip: Complex = from_str(&json).unwrap();
        assert_eq!(roundtrip, val);

        let pretty = to_string_pretty(&val).unwrap();
        let roundtrip_pretty: Complex = from_str(&pretty).unwrap();
        assert_eq!(roundtrip_pretty, val);

        // IgnoredAny skips deeply nested subtrees cleanly
        let with_skip = r#"{"keep":42,"drop":{"nested":[1,{"x":[true,false,null,"str"]}]}}"#;
        #[derive(Debug, PartialEq)]
        struct KeepOnly {
            keep: u64,
        }
        impl<'de> Deserialize<'de> for KeepOnly {
            fn deserialize<D: de::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
                struct V;
                impl<'de> Visitor<'de> for V {
                    type Value = KeepOnly;
                    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                        f.write_str("KeepOnly")
                    }
                    fn visit_map<A: MapAccess<'de>>(
                        self,
                        mut map: A,
                    ) -> Result<Self::Value, A::Error> {
                        let mut keep = None;
                        while let Some(k) = map.next_key::<&str>()? {
                            if k == "keep" {
                                keep = Some(map.next_value::<u64>()?);
                            } else {
                                let _: IgnoredAny = map.next_value()?;
                            }
                        }
                        Ok(KeepOnly {
                            keep: keep.ok_or_else(|| de::Error::missing_field("keep"))?,
                        })
                    }
                }
                d.deserialize_struct("KeepOnly", &["keep"], V)
            }
        }
        assert_eq!(
            from_str::<KeepOnly>(with_skip).unwrap(),
            KeepOnly { keep: 42 }
        );

        // JSONC support via `from_jsonc_str`
        let jsonc = "// comment\n{\n  \"1\": true,\n  \"2\": false, /* trailing */\n}";
        let int_map: BTreeMap<u32, bool> = from_jsonc_str(jsonc).unwrap();
        assert_eq!(int_map.get(&1), Some(&true));
        assert_eq!(int_map.get(&2), Some(&false));
        let reencoded = to_string(&int_map).unwrap();
        assert_eq!(reencoded, r#"{"1":true,"2":false}"#);
    }

    #[test]
    fn enum_unit_and_newtype_variants_roundtrip() {
        #[derive(Debug, PartialEq)]
        enum Action {
            Ping,
            Count(u32),
        }
        impl Serialize for Action {
            fn serialize<S: ser::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
                match *self {
                    Action::Ping => s.serialize_unit_variant("Action", 0, "Ping"),
                    Action::Count(n) => s.serialize_newtype_variant("Action", 1, "Count", &n),
                }
            }
        }
        impl<'de> Deserialize<'de> for Action {
            fn deserialize<D: de::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
                enum Tag {
                    Ping,
                    Count,
                }
                impl<'de> Deserialize<'de> for Tag {
                    fn deserialize<D2: de::Deserializer<'de>>(d2: D2) -> Result<Self, D2::Error> {
                        struct TV;
                        impl<'de> Visitor<'de> for TV {
                            type Value = Tag;
                            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                                f.write_str("Action variant")
                            }
                            fn visit_str<E: de::Error>(self, v: &str) -> Result<Tag, E> {
                                match v {
                                    "Ping" => Ok(Tag::Ping),
                                    "Count" => Ok(Tag::Count),
                                    _ => Err(E::unknown_variant(v, &["Ping", "Count"])),
                                }
                            }
                        }
                        d2.deserialize_identifier(TV)
                    }
                }
                struct AV;
                impl<'de> Visitor<'de> for AV {
                    type Value = Action;
                    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                        f.write_str("Action")
                    }
                    fn visit_enum<A: EnumAccess<'de>>(
                        self,
                        data: A,
                    ) -> Result<Self::Value, A::Error> {
                        match data.variant::<Tag>()? {
                            (Tag::Ping, v) => {
                                v.unit_variant()?;
                                Ok(Action::Ping)
                            }
                            (Tag::Count, v) => Ok(Action::Count(v.newtype_variant()?)),
                        }
                    }
                }
                d.deserialize_enum("Action", &["Ping", "Count"], AV)
            }
        }

        let items = alloc::vec![Action::Ping, Action::Count(77)];
        let s = to_string(&items).unwrap();
        assert_eq!(s, r#"["Ping",{"Count":77}]"#);
        assert_eq!(from_str::<Vec<Action>>(&s).unwrap(), items);
    }
}
