// SPDX-License-Identifier: AGPL-3.0-only

//! Owned JSON `Value` handles and SoA `Arena` storage (`#![no_std] + alloc` and `std`).
#[cfg(feature = "dom")]
use super::intern::{KnownKey, StringIndex};
use alloc::string::String;
#[cfg(feature = "dom")]
use alloc::{borrow::Cow, vec::Vec};
use core::fmt;
/// A JSON number preserving exact `i64`/`u64` integers vs IEEE-754 `f64` floats.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Number {
    I64(i64),
    U64(u64),
    F64(f64),
}
const I64_LIMIT: f64 = 9_223_372_036_854_775_808.0;
const U64_LIMIT: f64 = 18_446_744_073_709_551_616.0;
#[inline(always)]
fn is_integral(v: f64) -> bool {
    v.abs() >= I64_LIMIT || v - (v as i64 as f64) == 0.0
}
impl Number {
    /// Lossy numeric view.
    #[inline]
    pub fn as_f64(&self) -> f64 {
        match *self {
            Number::I64(i) => i as f64,
            Number::U64(u) => u as f64,
            Number::F64(f) => f,
        }
    }
    /// Exact signed 64-bit integer view if in `[i64::MIN, i64::MAX]`.
    #[inline]
    pub fn as_i64(&self) -> Option<i64> {
        match *self {
            Number::I64(i) => Some(i),
            Number::U64(u) => i64::try_from(u).ok(),
            Number::F64(f) if is_integral(f) && f >= i64::MIN as f64 && f < I64_LIMIT => {
                Some(f as i64)
            }
            Number::F64(_) => None,
        }
    }
    /// Exact unsigned 64-bit integer view if in `[0, u64::MAX]`.
    #[inline]
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Number::I64(i) => u64::try_from(i).ok(),
            Number::U64(u) => Some(u),
            Number::F64(f) if is_integral(f) && (0.0..U64_LIMIT).contains(&f) => Some(f as u64),
            Number::F64(_) => None,
        }
    }
    /// Returns `true` when represented as an exact integer (`I64` or `U64`).
    #[inline]
    pub fn is_integer(&self) -> bool {
        !matches!(self, Number::F64(_))
    }
}
impl fmt::Display for Number {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Number::I64(i) => write!(f, "{i}"),
            Number::U64(u) => write!(f, "{u}"),
            Number::F64(v) if !v.is_finite() => f.write_str("null"),
            Number::F64(v) => write!(f, "{v:?}"),
        }
    }
}
/// A parsed JSON value (16 bytes): an immediate primitive or `Copy` handle into an [`Arena`].
#[cfg(feature = "dom")]
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub enum Value {
    #[default]
    Null,
    Bool(bool),
    I64(i64),
    U64(u64),
    F64(f64),
    String(usize),
    Array(usize),
    Object(usize),
}
#[cfg(feature = "dom")]
const _: () = assert!(core::mem::size_of::<Value>() <= 16);
/// Owned Structure-of-Arrays arena storing all interned strings, arrays, and objects of a JSON document.
#[cfg(feature = "dom")]
#[derive(Clone, Default)]
pub struct Arena {
    strings: Vec<String>,
    index: StringIndex,
    array_elems: Vec<Value>,
    array_ranges: Vec<(u32, u32)>,
    obj_ranges: Vec<(u32, u32)>,
    obj_keys: Vec<u32>,
    obj_vals: Vec<Value>,
    root: Value,
    approx_bytes: usize,
    source_hint: usize,
}
#[cfg(feature = "dom")]
impl fmt::Debug for Arena {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Arena")
            .field("strings", &self.strings)
            .field("index", &self.index)
            .field("array_ranges", &self.array_ranges)
            .field("obj_ranges", &self.obj_ranges)
            .field("root", &self.root)
            .finish()
    }
}
#[cfg(feature = "dom")]
impl Arena {
    crate::impl_methods!(
        /// An empty arena.
        pub fn new() -> Self => Self::default();
        pub fn root(&self) -> Value => self.root;
        pub(crate) fn set_root(&mut self, v: Value) => self.root = v;
        pub(crate) fn set_source_hint(&mut self, len: usize) => self.source_hint = len;
        pub(crate) fn size_hint(&self) -> usize => self.source_hint.max(self.approx_bytes);
        /// Intern an owned `String` without duplicating on cache hit.
        pub fn intern(&mut self, s: String) -> usize => self.intern_cow(Cow::Owned(s));
        /// Intern a string slice without allocating on cache hit.
        pub fn intern_str(&mut self, s: &str) -> usize => self.intern_cow(Cow::Borrowed(s));
        pub fn num_arrays(&self) -> usize => self.array_ranges.len();
        pub fn num_objects(&self) -> usize => self.obj_ranges.len();
        pub fn object_len(&self, obj_idx: usize) -> usize => self.obj_ranges[obj_idx].1 as usize;
        pub fn get_string(&self, idx: usize) -> &str => &self.strings[idx];
        pub fn strings(&self) -> &[String] => &self.strings;
    );
    /// An arena pre-sized for expected counts.
    pub fn with_capacity(n_strings: usize, n_arrays: usize, n_objects: usize) -> Self {
        let mut a = Self::default();
        a.reserve_for(n_strings, n_arrays, n_objects);
        a
    }
    pub(crate) fn reserve_for(&mut self, n_strings: usize, n_arrays: usize, n_objects: usize) {
        self.strings.reserve(n_strings);
        self.array_ranges.reserve(n_arrays);
        self.array_elems.reserve(n_arrays.saturating_mul(2));
        self.obj_ranges.reserve(n_objects);
        self.obj_keys.reserve(n_objects.saturating_mul(2));
        self.obj_vals.reserve(n_objects.saturating_mul(2));
        self.index.reset_with_cap(n_strings.max(16));
    }
    #[inline(always)]
    pub fn get_array(&self, idx: usize) -> &[Value] {
        let (s, l) = self.array_ranges[idx];
        &self.array_elems[s as usize..s as usize + l as usize]
    }
    #[inline]
    pub fn object_entries(&self, obj_idx: usize) -> (&[u32], &[Value]) {
        let (s, l) = self.obj_ranges[obj_idx];
        let (s, e) = (s as usize, s as usize + l as usize);
        (&self.obj_keys[s..e], &self.obj_vals[s..e])
    }
    #[inline]
    pub fn object_iter(&self, obj_idx: usize) -> impl Iterator<Item = (usize, Value)> + '_ {
        let (ks, vs) = self.object_entries(obj_idx);
        ks.iter().zip(vs.iter()).map(|(&k, &v)| (k as usize, v))
    }
    #[inline(always)]
    pub(crate) fn intern_str_seeded_mode<const AES: bool>(
        &mut self,
        s: &str,
        seeds: (u64, u64),
    ) -> (usize, bool) {
        self.intern_cow_seeded_mode::<AES>(Cow::Borrowed(s), seeds)
    }
    #[inline]
    fn intern_cow(&mut self, s: Cow<'_, str>) -> usize {
        let seeds = super::intern::process_seeds();
        #[cfg(all(
            any(target_arch = "x86_64", target_arch = "x86"),
            target_feature = "sse2"
        ))]
        if s.len() > 16 && crate::detect::aes() {
            return self.intern_cow_seeded_mode::<true>(s, seeds).0;
        }
        self.intern_cow_seeded_mode::<false>(s, seeds).0
    }
    #[inline(always)]
    fn intern_cow_seeded_mode<const AES: bool>(
        &mut self,
        s: Cow<'_, str>,
        seeds: (u64, u64),
    ) -> (usize, bool) {
        let hash = super::intern::hash_bytes_seeded_mode::<AES>(s.as_bytes(), seeds);
        let next_idx = self.strings.len();
        let strings = &self.strings;
        let (index, existed) = self
            .index
            .intern_with(hash, s.as_bytes(), next_idx, |i| strings[i].as_bytes());
        if !existed {
            self.approx_bytes += s.len() + 2;
            crate::bpath_prim::fast_push(&mut self.strings, s.into_owned());
        }
        (index, existed)
    }
    #[inline(always)]
    pub(crate) fn begin_array(&mut self, len: usize) -> usize {
        let start = self.array_elems.len();
        self.array_elems.resize(start + len, Value::Null);
        start
    }
    #[inline(always)]
    pub(crate) unsafe fn write_array_elem(&mut self, idx: usize, v: Value) {
        unsafe { self.array_elems.as_mut_ptr().add(idx).write(v) };
    }
    #[inline(always)]
    pub(crate) fn finish_array(
        &mut self,
        start: usize,
        count: usize,
        reserved_len: usize,
    ) -> usize {
        if count < reserved_len && self.array_elems.len() == start + reserved_len {
            self.array_elems.truncate(start + count);
        }
        self.approx_bytes += count * 16 + 8;
        let idx = self.array_ranges.len();
        crate::bpath_prim::fast_push(&mut self.array_ranges, (start as u32, count as u32));
        idx
    }
    /// Flush staged `(key_id, Value)` pairs from `&mut staging[base..]` into flat SoA storage
    /// (last-wins deduplication if `dup_cand` is set, sorted when `count > 16`), then truncate `staging` to `base`.
    #[inline]
    pub(crate) fn push_object_staged(
        &mut self,
        staging: &mut Vec<(u32, Value)>,
        base: usize,
        dup_cand: bool,
        unsorted: bool,
    ) -> usize {
        let count = staging.len() - base;
        let start = self.obj_keys.len();
        if count > 1 && (dup_cand || unsorted) {
            let slice = &mut staging[base..];
            if dup_cand {
                let w = crate::index_parser::dedup_kv_slice(slice);
                staging.truncate(base + w);
            } else {
                slice.sort_unstable_by_key(|e| e.0);
            }
        }
        let entries = &staging[base..];
        let out_n = entries.len();
        self.approx_bytes += out_n * 20;
        if self.obj_keys.capacity() - start < out_n {
            crate::bpath_prim::vec_reserve_cold(&mut self.obj_keys, out_n);
        }
        if self.obj_vals.capacity() - start < out_n {
            crate::bpath_prim::vec_reserve_cold(&mut self.obj_vals, out_n);
        }
        unsafe {
            let mut kp = self.obj_keys.as_mut_ptr().add(start);
            let mut vp = self.obj_vals.as_mut_ptr().add(start);
            for &(k, v) in entries {
                kp.write(k);
                vp.write(v);
                kp = kp.add(1);
                vp = vp.add(1);
            }
            self.obj_keys.set_len(start + out_n);
            self.obj_vals.set_len(start + out_n);
        }
        staging.truncate(base);
        let idx = self.obj_ranges.len();
        crate::bpath_prim::fast_push(&mut self.obj_ranges, (start as u32, out_n as u32));
        idx
    }
    #[inline(always)]
    pub(crate) fn object_get_id(&self, obj_idx: usize, key_idx: u32) -> Option<Value> {
        let (ks, vs) = self.object_entries(obj_idx);
        let pos = if ks.len() <= 16 {
            crate::tape::find_u32_pos(ks, key_idx)?
        } else {
            ks.binary_search(&key_idx).ok()?
        };
        Some(vs[pos])
    }
    #[inline(always)]
    fn object_get_hash(&self, obj_idx: usize, hash: u64, key: &str) -> Option<Value> {
        let key_idx = self.index.lookup(hash, key, &self.strings)? as u32;
        self.object_get_id(obj_idx, key_idx)
    }
    pub fn object_get(&self, obj_idx: usize, key: &str) -> Option<Value> {
        self.object_get_hash(obj_idx, self.index.hash_of(key.as_bytes()), key)
    }
    pub fn object_get_known(&self, obj_idx: usize, key: &KnownKey<'_>) -> Option<Value> {
        self.object_get_hash(obj_idx, key.hash(), key.as_str())
    }
    #[inline]
    fn object_get_ref(&self, obj_idx: usize, key: &str) -> Option<&Value> {
        let key_idx =
            self.index
                .lookup(self.index.hash_of(key.as_bytes()), key, &self.strings)? as u32;
        let (ks, vs) = self.object_entries(obj_idx);
        let pos = if ks.len() <= 16 {
            crate::tape::find_u32_pos(ks, key_idx)?
        } else {
            ks.binary_search(&key_idx).ok()?
        };
        Some(&vs[pos])
    }
}
#[cfg(feature = "dom")]
const NULL_ARENA_VALUE: Value = Value::Null;
#[cfg(feature = "dom")]
impl core::str::FromStr for Arena {
    type Err = crate::parser::JsonParseError;
    #[inline]
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        crate::parser::parse(s)
    }
}
#[cfg(feature = "dom")]
impl core::ops::Index<&str> for Arena {
    type Output = Value;
    #[inline]
    fn index(&self, key: &str) -> &Self::Output {
        match self.root {
            Value::Object(obj_idx) => self
                .object_get_ref(obj_idx, key)
                .unwrap_or(&NULL_ARENA_VALUE),
            _ => &NULL_ARENA_VALUE,
        }
    }
}
#[cfg(feature = "dom")]
impl core::ops::Index<usize> for Arena {
    type Output = Value;
    #[inline]
    fn index(&self, index: usize) -> &Self::Output {
        match self.root {
            Value::Array(arr_idx) => self
                .get_array(arr_idx)
                .get(index)
                .unwrap_or(&NULL_ARENA_VALUE),
            _ => &NULL_ARENA_VALUE,
        }
    }
}
#[cfg(feature = "dom")]
impl Value {
    #[inline(always)]
    pub fn to_number(&self) -> Option<Number> {
        match *self {
            Value::I64(n) => Some(Number::I64(n)),
            Value::U64(n) => Some(Number::U64(n)),
            Value::F64(n) => Some(Number::F64(n)),
            _ => None,
        }
    }
    crate::impl_num_accessors!(self, to_number);
    crate::impl_methods!(
        pub fn num(v: f64) -> Self => Value::F64(v);
        pub fn is_null(&self) -> bool => matches!(self, Value::Null);
        pub fn is_bool(&self) -> bool => matches!(self, Value::Bool(_));
        pub fn is_number(&self) -> bool => matches!(self, Value::I64(_) | Value::U64(_) | Value::F64(_));
        pub fn is_string(&self) -> bool => matches!(self, Value::String(_));
        pub fn is_array(&self) -> bool => matches!(self, Value::Array(_));
        pub fn is_object(&self) -> bool => matches!(self, Value::Object(_));
        pub fn as_bool(&self) -> Option<bool> => match *self { Value::Bool(b) => Some(b), _ => None };
        pub fn as_number(&self) -> Option<f64> => match *self {
            Value::I64(n) => Some(n as f64),
            Value::U64(n) => Some(n as f64),
            Value::F64(n) => Some(n),
            _ => None,
        };
        pub fn as_str<'a>(&self, arena: &'a Arena) -> Option<&'a str> => match *self { Value::String(i) => Some(arena.get_string(i)), _ => None };
        pub fn as_array<'a>(&self, arena: &'a Arena) -> Option<&'a [Value]> => match *self { Value::Array(i) => Some(arena.get_array(i)), _ => None };
        pub fn object_len(&self, arena: &Arena) -> usize => match *self { Value::Object(i) => arena.object_len(i), _ => 0 };
        pub fn object_entries<'a>(&self, arena: &'a Arena) -> Option<(&'a [u32], &'a [Value])> => match *self { Value::Object(i) => Some(arena.object_entries(i)), _ => None };
        pub fn object_iter<'a>(&self, arena: &'a Arena) -> Option<impl Iterator<Item = (usize, Value)> + 'a> => match *self { Value::Object(i) => Some(arena.object_iter(i)), _ => None };
        pub fn get(&self, arena: &Arena, key: &str) -> Option<Value> => match *self { Value::Object(i) => arena.object_get(i, key), _ => None };
        pub fn get_index(&self, arena: &Arena, index: usize) -> Option<Value> => match *self { Value::Array(i) => arena.get_array(i).get(index).copied(), _ => None };
        pub fn is_empty(&self, arena: &Arena) -> bool => self.len(arena) == 0;
        pub fn get_path(&self, arena: &Arena, path: &str) -> Option<Value> => path.split('.').try_fold(*self, |cur, k| cur.get(arena, k));
        pub fn contains_key(&self, arena: &Arena, key: &str) -> bool => self.get(arena, key).is_some();
    );
    pub fn len(&self, arena: &Arena) -> usize {
        match *self {
            Value::Array(i) => arena.get_array(i).len(),
            Value::Object(i) => arena.object_len(i),
            _ => 0,
        }
    }
    pub fn keys<'a>(&self, arena: &'a Arena) -> Vec<&'a str> {
        match *self {
            Value::Object(i) => arena
                .object_entries(i)
                .0
                .iter()
                .map(|&k| arena.get_string(k as usize))
                .collect(),
            _ => Vec::new(),
        }
    }
    pub fn values(&self, arena: &Arena) -> Vec<Value> {
        match *self {
            Value::Object(i) => arena.object_entries(i).1.to_vec(),
            _ => Vec::new(),
        }
    }
}
#[cfg(feature = "dom")]
macro_rules! impl_value_from {
    ($($t:ty => |$v:ident| $e:expr),* $(,)?) => {$(
        impl From<$t> for Value { fn from($v: $t) -> Self { $e } }
    )*};
}
#[cfg(feature = "dom")]
impl_value_from! {
    bool => |b| Value::Bool(b),
    f64 => |n| Value::num(n),
    f32 => |n| Value::num(n as f64),
    i64 => |n| Value::I64(n),
    i32 => |n| Value::I64(i64::from(n)),
    u32 => |n| Value::I64(i64::from(n)),
    u64 => |n| i64::try_from(n).map_or(Value::U64(n), Value::I64),
    usize => |n| Value::from(n as u64),
    String => |_s| panic!("Value::from(String) needs an arena; use arena.intern(value) and Value::String(idx)"),
}
#[cfg(feature = "dom")]
impl fmt::Display for Arena {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&crate::parser::to_string(self.root(), self))
    }
}
pub fn escape_json_string(s: &str) -> String {
    if crate::serialize::find_next_escape(s.as_bytes()).is_none() {
        return String::from(s);
    }
    let mut buf = alloc::vec::Vec::with_capacity(s.len().saturating_add(16));
    let mode = crate::serialize::select_escape_mode();
    crate::serialize::push_quoted_vec::<false>(&mut buf, mode, s, false);
    let inner_len = buf.len().saturating_sub(2);
    unsafe {
        core::ptr::copy(buf.as_ptr().add(1), buf.as_mut_ptr(), inner_len);
        buf.set_len(inner_len);
        String::from_utf8_unchecked(buf)
    }
}
/// Append `s` to `out` with JSON string escaping applied, allocating nothing.
pub fn write_escaped<W: core::fmt::Write>(out: &mut W, s: &str) -> core::fmt::Result {
    let (bytes, mut start, mut esc_buf) = (s.as_bytes(), 0usize, [0u8; 6]);
    while let Some(rel) = crate::serialize::find_next_escape(&bytes[start..]) {
        let i = start + rel;
        if i > start {
            out.write_str(&s[start..i])?;
        }
        let esc = crate::serialize::escape_seq(bytes[i], &mut esc_buf);
        out.write_str(unsafe { core::str::from_utf8_unchecked(esc) })?;
        start = i + 1;
    }
    if start < bytes.len() {
        out.write_str(&s[start..])?;
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "dom")]
    use crate::{parse, to_string, to_string_pretty};
    #[test]
    fn integer_and_range_views_agree_with_exact_bounds() {
        const CASES: &[(f64, Option<i64>, Option<u64>)] = &[
            (0.0, Some(0), Some(0)),
            (-0.0, Some(0), Some(0)),
            (1.0, Some(1), Some(1)),
            (-1.0, Some(-1), None),
            (1.5, None, None),
            (-1.5, None, None),
            (0.5, None, None),
            (
                9007199254740992.0,
                Some(9007199254740992),
                Some(9007199254740992),
            ),
            (I64_LIMIT, None, Some(9_223_372_036_854_775_808)),
            (-I64_LIMIT, Some(i64::MIN), None),
            (1e19, None, Some(10_000_000_000_000_000_000)),
            (1.5e19, None, Some(15_000_000_000_000_000_000)),
            (
                18_446_744_073_709_549_568.0,
                None,
                Some(18_446_744_073_709_549_568),
            ),
            (U64_LIMIT, None, None),
            (1e308, None, None),
            (f64::INFINITY, None, None),
            (f64::NEG_INFINITY, None, None),
            (f64::NAN, None, None),
        ];
        for &(v, i, u) in CASES {
            assert_eq!(
                (Number::F64(v).as_i64(), Number::F64(v).as_u64()),
                (i, u),
                "v={v}"
            );
        }
    }
    #[cfg(feature = "dom")]
    #[test]
    fn floats_overflow_and_integer_forms() {
        const FMT_CASES: &[(f64, &str)] = &[
            (f64::MAX, "1.7976931348623157e308"),
            (5e-324, "5e-324"),
            (1.7976931348623157e308, "1.7976931348623157e308"),
            (1.0, "1.0"),
            (0.1, "0.1"),
            (100.0, "100.0"),
            (f64::NAN, "null"),
            (f64::INFINITY, "null"),
        ];
        for &(v, want) in FMT_CASES {
            let mut a = Arena::new();
            a.set_root(Value::num(v));
            assert_eq!(to_string(a.root(), &a), want);
        }
        for src in ["1e400", "-1e400", "1e999999", "[1e400]"] {
            assert!(
                parse(src).expect_err(src).message.contains("out of range"),
                "{src}"
            );
        }
        const INTS: &[&str] = &[
            "9007199254740993",
            "-9007199254740993",
            "18446744073709551615",
            "-9223372036854775808",
            "9223372036854775807",
            "0",
            "-0",
            "42",
        ];
        let p = |s| parse(s).unwrap();
        for &src in INTS {
            let a = p(src);
            assert!(
                a.root() == parse(&to_string(a.root(), &a)).unwrap().root()
                    && a.root().to_number().unwrap().is_integer(),
                "{src}"
            );
        }
        assert_eq!(
            (
                p("9007199254740993").root().as_i64(),
                p("18446744073709551615").root().as_u64()
            ),
            (Some(9007199254740993), Some(u64::MAX))
        );
        assert_eq!(
            (p("1.5").root().as_f64(), p("1e3").root().as_f64()),
            (Some(1.5), Some(1000.0))
        );
        assert!(!p("1000.0").root().to_number().unwrap().is_integer());
        assert_eq!(
            (
                to_string(p("1.5").root(), &p("1.5")),
                to_string(p("42").root(), &p("42"))
            ),
            (String::from("1.5"), String::from("42"))
        );
    }
    #[cfg(feature = "dom")]
    #[test]
    fn object_keys_interning_depth_and_from() {
        const KEYS: &[&str] = &[
            "plain",
            "has \"quote\"",
            "has \\ backslash",
            "has\nnewline",
            "has\ttab",
            "has\u{1}control",
            "emoji \u{1F3AF}",
            "",
        ];
        for key in KEYS {
            let mut raw = String::new();
            let _ = write_escaped(&mut raw, key);
            let arena = parse(&alloc::format!("{{\"{raw}\":1}}")).unwrap();
            for text in [
                to_string(arena.root(), &arena),
                to_string_pretty(arena.root(), &arena),
            ] {
                assert!(
                    parse(&text).unwrap().root().contains_key(&arena, key),
                    "{key:?}: {text}"
                );
            }
        }
        assert!(parse(&("[".repeat(200) + &"]".repeat(200))).is_err());
        assert!(parse(&("[".repeat(100) + &"]".repeat(100))).is_ok());
        assert!(parse(&("{\"a\":".repeat(200) + "1" + &"}".repeat(200))).is_err());
        let a = parse(r#"{"a":"a","a":"a"}"#).unwrap();
        assert_eq!(
            (
                a.strings().iter().filter(|s| *s == "a").count(),
                a.strings().len()
            ),
            (1, 1)
        );
        assert_eq!(
            (
                Value::from(i64::MAX).as_i64(),
                Value::from(i64::MIN).as_i64()
            ),
            (Some(i64::MAX), Some(i64::MIN))
        );
        assert_eq!(
            (
                Value::from(u64::MAX).as_u64(),
                Value::from(u64::MAX).as_i64()
            ),
            (Some(u64::MAX), None)
        );
        assert_eq!(
            (
                Value::from(i32::MIN).as_i64(),
                Value::from(u32::MAX).as_u64(),
                Value::from(usize::MAX).as_u64()
            ),
            (
                Some(i64::from(i32::MIN)),
                Some(u64::from(u32::MAX)),
                Some(usize::MAX as u64)
            )
        );
    }
}
