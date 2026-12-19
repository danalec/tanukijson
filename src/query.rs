// SPDX-License-Identifier: Apache-2.0

//! RFC 6901 JSON Pointer and RFC 9535 JSONPath query support across all `tanukijson` models (`std`).
//!
//! ```rust
//! use tanukijson::{parse_tape, CompiledJsonPath, QueryError};
//!
//! let tape = parse_tape(r#"{"users":[{"name":"ada"},{"name":"lin"}]}"#)?;
//! assert_eq!(tape.at_pointer("/users/0/name")?.as_str(), Some("ada"));
//! assert_eq!(tape.at_path("$.users[1].name")?.as_str(), Some("lin"));
//!
//! let compiled = CompiledJsonPath::parse("$.users[*].name")?;
//! let hits = tape.query_compiled(&compiled);
//! assert_eq!(hits.len(), 2);
//! assert_eq!(hits[0].as_str(), Some("ada"));
//! assert_eq!(hits[1].as_str(), Some("lin"));
//! # Ok::<(), QueryError>(())
//! ```
use crate::index_parser::{decode_simple_escape, decode_unicode_escape, error_at_static};
use crate::intern::KnownKey;
use crate::ondemand::{LazyOndemand, LazyValue, Ondemand, Value as OndemandValue};
use crate::parser::JsonParseError;
use crate::tape::{FlatArena, FlatValue, Tape, TapeValue};
use crate::token_ondemand::{TokenOndemand, TokenValue};
#[cfg(feature = "dom")]
use crate::value::{Arena, Value};
use alloc::{format, string::String, vec, vec::Vec};
use core::{cell::RefCell, fmt};
/// Errors produced when parsing or evaluating a JSON Pointer or JSONPath query.
#[derive(Clone, Debug)]
pub enum QueryError {
    /// Malformed RFC 6901 JSON Pointer syntax.
    InvalidPointer(String),
    /// Malformed JSONPath expression or unsupported single-value path.
    InvalidPath(String),
    /// Referenced object key does not exist.
    NoSuchField(String),
    /// Referenced array index is out of bounds.
    IndexOutOfBounds { index: usize, len: usize },
    /// Expected an object or array at this step, found a different JSON type.
    IncorrectType { expected: &'static str },
    /// Underlying JSON parse error encountered during lazy/streaming traversal.
    ParseError(JsonParseError),
}
impl From<JsonParseError> for QueryError {
    fn from(err: JsonParseError) -> Self {
        Self::ParseError(err)
    }
}
impl fmt::Display for QueryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPointer(m) => write!(f, "Invalid JSON Pointer: {m}"),
            Self::InvalidPath(m) => write!(f, "Invalid JSONPath: {m}"),
            Self::NoSuchField(k) => write!(f, "No such field: '{k}'"),
            Self::IndexOutOfBounds { index, len } => {
                write!(f, "Index {index} out of bounds for array of length {len}")
            }
            Self::IncorrectType { expected } => write!(f, "Incorrect type: expected {expected}"),
            Self::ParseError(err) => write!(f, "JSON parse error: {err}"),
        }
    }
}
impl core::error::Error for QueryError {}
macro_rules! err_ctor {
    ($fn_name:ident, $var:ident) => {
        fn $fn_name(msg: &str) -> QueryError {
            QueryError::$var(String::from(msg))
        }
    };
}
err_ctor!(inv_ptr, InvalidPointer);
err_ctor!(inv_path, InvalidPath);
fn inv_fmt(args: fmt::Arguments<'_>) -> QueryError {
    QueryError::InvalidPath(format!("{args}"))
}
fn decode_pointer_into(raw: &str, out: &mut String) -> Result<(), QueryError> {
    crate::index_parser::decode_rfc6901_segment_into(raw, out).map_err(|i| {
        match raw.as_bytes().get(i + 1) {
            Some(&other) => {
                QueryError::InvalidPointer(format!("invalid escape '~{}'", other as char))
            }
            None => inv_ptr("trailing '~' in reference token"),
        }
    })
}
fn walk_pointer_tokens(
    pointer: &str,
    mut step: impl FnMut(&str) -> Result<(), QueryError>,
) -> Result<(), QueryError> {
    if pointer.is_empty() {
        return Ok(());
    }
    if !pointer.starts_with('/') {
        return Err(inv_ptr("non-empty JSON Pointer must start with '/'"));
    }
    let mut scratch = String::new();
    for raw in pointer[1..].split('/') {
        if !raw.contains('~') {
            step(raw)?;
        } else {
            decode_pointer_into(raw, &mut scratch)?;
            step(&scratch)?;
        }
    }
    Ok(())
}
fn parse_pointer_array_index(token: &str, len_hint: Option<usize>) -> Result<usize, QueryError> {
    let oob = |index| QueryError::IndexOutOfBounds {
        index,
        len: len_hint.unwrap_or(0),
    };
    if token == "-" {
        return Err(oob(len_hint.unwrap_or(0)));
    }
    let bytes = token.as_bytes();
    let bad = |expected| QueryError::IncorrectType { expected };
    if token.is_empty() || (bytes.len() > 1 && bytes[0] == b'0') {
        return Err(bad(if token.is_empty() {
            "non-negative integer array index"
        } else {
            "canonical array index without leading zero"
        }));
    }
    let mut idx = 0usize;
    for &b in bytes {
        let d = b.wrapping_sub(b'0');
        if d > 9 {
            return Err(bad("non-negative integer array index"));
        }
        idx = idx
            .checked_mul(10)
            .and_then(|v| v.checked_add(usize::from(d)))
            .ok_or_else(|| oob(usize::MAX))?;
    }
    Ok(idx)
}
fn append_pointer_token(out: &mut String, key: &str) {
    out.push('/');
    crate::index_parser::encode_rfc6901_segment_into(key, out);
}
/// Selector inside a JSONPath bracket expression `[...]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PathSelector {
    Field(String),
    Index(isize),
    Slice {
        start: Option<isize>,
        end: Option<isize>,
        step: isize,
    },
    Wildcard,
}
/// Compiled JSONPath step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PathSegment {
    Field(String),
    Index(isize),
    Slice {
        start: Option<isize>,
        end: Option<isize>,
        step: isize,
    },
    Wildcard,
    Union(Vec<PathSelector>),
    RecursiveField(String),
    RecursiveWildcard,
    RecursiveUnion(Vec<PathSelector>),
}
/// Pre-compiled JSONPath query for repeated evaluation (with pre-hashed [`KnownKey`] lookups).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledJsonPath {
    segments: Vec<PathSegment>,
    segment_hashes: Vec<Option<u64>>,
    has_non_deterministic: bool,
}
impl CompiledJsonPath {
    /// Parse a JSONPath query string (e.g. `"$.statuses[*].user.id_str"`, `".a[0].b"`, `"$"`).
    pub fn parse(path: &str) -> Result<Self, QueryError> {
        let s = path.trim();
        if s.is_empty() {
            return Err(inv_path("empty JSONPath"));
        }
        let s = s.strip_prefix('$').unwrap_or(s);
        let (bytes, mut i, mut segments, mut non_det) = (s.as_bytes(), 0usize, Vec::new(), false);
        if !s.is_empty() && !matches!(bytes[0], b'.' | b'[') {
            return Err(inv_fmt(format_args!("expected '.' or '[' in '{path}'")));
        }
        while i < bytes.len() {
            if bytes[i] == b'.' {
                let rec = bytes.get(i + 1) == Some(&b'.');
                i += 1 + usize::from(rec);
                non_det |= rec;
                if i >= bytes.len() {
                    return Err(inv_path("trailing '.' in JSONPath"));
                }
                if bytes[i] == b'*' {
                    i += 1;
                    non_det = true;
                    segments.push(if rec {
                        PathSegment::RecursiveWildcard
                    } else {
                        PathSegment::Wildcard
                    });
                } else if rec && bytes[i] == b'[' {
                    let (sels, ni) = parse_bracket_selectors(s, i)?;
                    i = ni;
                    segments.push(match sels.as_slice() {
                        [PathSelector::Field(k)] => PathSegment::RecursiveField(k.clone()),
                        [PathSelector::Wildcard] => PathSegment::RecursiveWildcard,
                        _ => PathSegment::RecursiveUnion(sels.into_vec()),
                    });
                } else {
                    let (ident, ni) = parse_dot_ident(s, i)?;
                    i = ni;
                    let k = String::from(ident);
                    segments.push(if rec {
                        PathSegment::RecursiveField(k)
                    } else {
                        PathSegment::Field(k)
                    });
                }
            } else if bytes[i] == b'[' {
                let (sels, ni) = parse_bracket_selectors(s, i)?;
                i = ni;
                if sels.len() == 1 {
                    match sels.into_vec().pop().expect("len == 1") {
                        PathSelector::Field(k) => segments.push(PathSegment::Field(k)),
                        PathSelector::Index(idx) => {
                            non_det |= idx < 0;
                            segments.push(PathSegment::Index(idx));
                        }
                        PathSelector::Slice { start, end, step } => {
                            non_det = true;
                            segments.push(PathSegment::Slice { start, end, step });
                        }
                        PathSelector::Wildcard => {
                            non_det = true;
                            segments.push(PathSegment::Wildcard);
                        }
                    }
                } else {
                    non_det = true;
                    segments.push(PathSegment::Union(sels.into_vec()));
                }
            } else {
                return Err(inv_fmt(format_args!(
                    "unexpected '{}' in '{path}'",
                    bytes[i] as char
                )));
            }
        }
        let segment_hashes = segments
            .iter()
            .map(|seg| match seg {
                PathSegment::Field(k) | PathSegment::RecursiveField(k) => {
                    Some(KnownKey::new(k).hash())
                }
                _ => None,
            })
            .collect();
        Ok(Self {
            segments,
            segment_hashes,
            has_non_deterministic: non_det,
        })
    }
    crate::impl_methods!(
        pub fn segments(&self) -> &[PathSegment] => &self.segments;
        pub fn is_deterministic(&self) -> bool => !self.has_non_deterministic;
    );
    #[inline(always)]
    fn known_key_at(&self, seg_idx: usize) -> Option<KnownKey<'_>> {
        let hash = *self.segment_hashes.get(seg_idx)?.as_ref()?;
        match &self.segments[seg_idx] {
            PathSegment::Field(k) | PathSegment::RecursiveField(k) => {
                Some(KnownKey { key: k, hash })
            }
            _ => None,
        }
    }
    /// Compile a deterministic single-path query (`$.a.b[0].c`) into a [`crate::venturi::ProjectionPlan`].
    #[cfg(feature = "venturi")]
    pub fn try_compile_to_venturi(
        &self,
        kind: crate::venturi::ColKind,
    ) -> Option<crate::venturi::ProjectionPlan> {
        if self.has_non_deterministic || self.segments.is_empty() {
            return None;
        }
        let mut ptr = String::with_capacity(self.segments.len() * 8);
        for seg in &self.segments {
            match seg {
                PathSegment::Field(k) => {
                    crate::venturi::plan::push_escaped_pointer_segment(&mut ptr, k)
                }
                PathSegment::Index(idx) if *idx >= 0 => {
                    let _ = fmt::write(&mut ptr, format_args!("/{idx}"));
                }
                _ => return None,
            }
        }
        crate::venturi::ProjectionPlan::compile(&[crate::venturi::ColSpec {
            pointer: &ptr,
            kind,
        }])
        .ok()
    }
}
fn parse_dot_ident(s: &str, start: usize) -> Result<(&str, usize), QueryError> {
    let (bytes, mut i) = (s.as_bytes(), start);
    while i < bytes.len() && bytes[i] != b'.' && bytes[i] != b'[' {
        if bytes[i].is_ascii_whitespace() {
            return Err(inv_fmt(format_args!("whitespace in identifier '{s}'")));
        }
        i += 1;
    }
    if i == start {
        return Err(inv_fmt(format_args!(
            "empty identifier at {start} in '{s}'"
        )));
    }
    Ok((&s[start..i], i))
}
fn decode_bracket_quoted(
    s: &str,
    bytes: &[u8],
    start_quote: usize,
) -> Result<(String, usize), QueryError> {
    let (quote, mut i, mut key, mut cs) = (
        bytes[start_quote],
        start_quote + 1,
        String::new(),
        start_quote + 1,
    );
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            key.push_str(&s[cs..i]);
            let esc = *bytes
                .get(i + 1)
                .ok_or_else(|| inv_path("unterminated escape"))?;
            if let Some(ch) = (esc == quote).then_some(char::from(quote)).or_else(|| {
                (esc != b'"')
                    .then(|| decode_simple_escape(esc).map(char::from))
                    .flatten()
            }) {
                key.push(ch);
                i += 2;
            } else if esc == b'u' {
                let (c, ni) = decode_unicode_escape(bytes, i + 2, bytes.len())
                    .map_err(|(_, m)| inv_path(m))?;
                key.push(c);
                i = ni;
            } else {
                return Err(inv_fmt(format_args!(
                    "invalid escape '\\{}'",
                    s[i + 1..].chars().next().unwrap_or('?')
                )));
            }
            cs = i;
        } else if bytes[i] == quote {
            key.push_str(&s[cs..i]);
            return Ok((key, i + 1));
        } else if bytes[i] < 0x20 {
            return Err(inv_path("unescaped control character in selector string"));
        } else {
            i += 1;
        }
    }
    Err(inv_path("unclosed quoted key inside '[...]'"))
}
fn parse_bracket_selectors(
    s: &str,
    open_idx: usize,
) -> Result<(crate::bpath_prim::SmallBuf<PathSelector, 4>, usize), QueryError> {
    let parse_int = |p: &str, raw: &str| {
        let pb = p.as_bytes();
        let valid_syntax = if pb == b"0" {
            true
        } else {
            let digits = pb.strip_prefix(b"-").unwrap_or(pb);
            !digits.is_empty()
                && digits[0] >= b'1'
                && digits[0] <= b'9'
                && digits[1..].iter().all(u8::is_ascii_digit)
        };
        const MAX_IJSON: i64 = (1i64 << 53) - 1;
        valid_syntax
            .then(|| p.parse::<i64>().ok())
            .flatten()
            .filter(|&x| (-MAX_IJSON..=MAX_IJSON).contains(&x))
            .and_then(|x| isize::try_from(x).ok())
            .ok_or_else(|| inv_fmt(format_args!("invalid integer '{p}' in '{raw}'")))
    };
    let parse_opt = |p: &str, raw: &str| {
        (!p.trim().is_empty())
            .then(|| parse_int(p.trim(), raw))
            .transpose()
    };
    let (bytes, mut i, mut out) = (
        s.as_bytes(),
        open_idx + 1,
        crate::bpath_prim::SmallBuf::<PathSelector, 4>::new(),
    );
    loop {
        i += bytes[i..]
            .iter()
            .take_while(|b| b.is_ascii_whitespace())
            .count();
        let &b = bytes.get(i).ok_or_else(|| inv_path("unclosed '['"))?;
        if b == b'\'' || b == b'"' {
            let (key, ni) = decode_bracket_quoted(s, bytes, i)?;
            i = ni;
            out.push(PathSelector::Field(key));
        } else if b == b'*' {
            i += 1;
            out.push(PathSelector::Wildcard);
        } else {
            let start = i;
            while i < bytes.len() && bytes[i] != b',' && bytes[i] != b']' {
                i += 1;
            }
            let raw = s[start..i].trim();
            if raw.is_empty() {
                return Err(inv_path("empty selector inside '[...]'"));
            }
            if let Some((s_str, rest)) = raw.split_once(':') {
                let (e_str, step_str) = match rest.split_once(':') {
                    Some((e, st)) if !st.contains(':') => (e, Some(st.trim())),
                    Some(_) => return Err(inv_fmt(format_args!("invalid slice '{raw}'"))),
                    None => (rest, None),
                };
                let step = step_str
                    .filter(|p| !p.is_empty())
                    .map_or(Ok(1), |p| parse_int(p, raw))?;
                out.push(PathSelector::Slice {
                    start: parse_opt(s_str, raw)?,
                    end: parse_opt(e_str, raw)?,
                    step,
                });
            } else {
                out.push(PathSelector::Index(parse_int(raw, raw)?));
            }
        }
        i += bytes[i..]
            .iter()
            .take_while(|b| b.is_ascii_whitespace())
            .count();
        match bytes.get(i).copied() {
            Some(b',') => i += 1,
            Some(b']') => return Ok((out, i + 1)),
            Some(o) => {
                return Err(inv_fmt(format_args!(
                    "expected ',' or ']', found '{}'",
                    o as char
                )));
            }
            None => return Err(inv_path("unclosed '['")),
        }
    }
}
/// Convert a deterministic JSONPath into an RFC 6901 JSON Pointer.
pub fn json_path_to_pointer(path: &str) -> Result<String, QueryError> {
    let compiled = CompiledJsonPath::parse(path)?;
    if !compiled.is_deterministic() {
        return Err(inv_path(
            "non-deterministic JSONPath cannot be converted to a JSON Pointer",
        ));
    }
    let mut ptr = String::with_capacity(path.len());
    for seg in &compiled.segments {
        match seg {
            PathSegment::Field(k) => append_pointer_token(&mut ptr, k),
            PathSegment::Index(idx) if *idx >= 0 => {
                let _ = fmt::write(&mut ptr, format_args!("/{idx}"));
            }
            _ => return Err(inv_path("non-deterministic JSONPath segment")),
        }
    }
    Ok(ptr)
}
trait QueryNode<'a>: Copy {
    fn is_object(self) -> bool;
    fn is_array(self) -> bool;
    fn container_len(self) -> usize;
    #[inline(always)]
    fn container_len_hint(self) -> usize {
        self.container_len()
    }
    fn object_get(self, key: &str) -> Option<Self>;
    #[inline(always)]
    fn object_get_known(self, key: &KnownKey<'_>) -> Option<Self> {
        self.object_get(key.as_str())
    }
    fn array_get(self, index: usize) -> Option<Self>;
    #[inline]
    fn array_get_signed(self, idx: isize) -> Option<Self> {
        resolve_array_index(idx, self.container_len()).and_then(|u| self.array_get(u))
    }
    fn push_object_values(self, out: &mut Vec<Self>);
    fn push_array_values(self, out: &mut Vec<Self>);
    fn push_array_slice(
        self,
        start: Option<isize>,
        end: Option<isize>,
        step: isize,
        out: &mut Vec<Self>,
    ) {
        if self.is_array() {
            for_each_slice_index(self.container_len(), start, end, step, |u| {
                out.extend(self.array_get(u));
            });
        }
    }
    fn eval_recursive(self, seg: &PathSegment, next: &mut Vec<Self>, stack: &mut Vec<Self>) {
        match seg {
            PathSegment::RecursiveField(k) => {
                walk_descendants(self, stack, |d| step_field(d, k, next))
            }
            PathSegment::RecursiveWildcard => {
                walk_descendants(self, stack, |d| eval_wildcard(d, next))
            }
            PathSegment::RecursiveUnion(sels) => walk_descendants(self, stack, |d| {
                sels.iter().for_each(|s| eval_sel(d, s, next))
            }),
            _ => {}
        }
    }
}
fn resolve_array_index(idx: isize, len: usize) -> Option<usize> {
    if idx >= 0 {
        usize::try_from(idx).ok().filter(|&u| u < len)
    } else {
        len.checked_sub(idx.unsigned_abs())
    }
}
fn for_each_slice_index(
    len: usize,
    start: Option<isize>,
    end: Option<isize>,
    step: isize,
    mut f: impl FnMut(usize),
) {
    if step == 0 || len == 0 {
        return;
    }
    let len_i = len as isize;
    let norm = |b: Option<isize>, def: isize| b.map_or(def, |v| if v >= 0 { v } else { len_i + v });
    if step > 0 {
        let (mut cur, end_i) = (
            norm(start, 0).clamp(0, len_i),
            norm(end, len_i).clamp(0, len_i),
        );
        while cur < end_i {
            f(cur as usize);
            cur = cur.checked_add(step).unwrap_or(end_i);
        }
    } else {
        let (mut cur, end_i) = (
            norm(start, len_i - 1).clamp(-1, len_i - 1),
            norm(end, -len_i - 1).clamp(-1, len_i - 1),
        );
        while cur > end_i {
            f(cur as usize);
            cur = cur.checked_add(step).unwrap_or(end_i);
        }
    }
}
fn step_node_field<'a, N: QueryNode<'a>>(cur: N, key: &str) -> Result<N, QueryError> {
    if !cur.is_object() {
        return Err(QueryError::IncorrectType { expected: "object" });
    }
    cur.object_get(key)
        .ok_or_else(|| QueryError::NoSuchField(String::from(key)))
}
fn step_node_index<'a, N: QueryNode<'a>>(cur: N, idx: usize) -> Result<N, QueryError> {
    if !cur.is_array() {
        return Err(QueryError::IncorrectType { expected: "array" });
    }
    let len = cur.container_len();
    cur.array_get(idx)
        .ok_or(QueryError::IndexOutOfBounds { index: idx, len })
}
fn eval_pointer<'a, N: QueryNode<'a>>(mut cur: N, pointer: &str) -> Result<N, QueryError> {
    walk_pointer_tokens(pointer, |tok| {
        cur = if cur.is_object() {
            step_node_field(cur, tok)?
        } else if cur.is_array() {
            step_node_index(
                cur,
                parse_pointer_array_index(tok, Some(cur.container_len()))?,
            )?
        } else {
            return Err(QueryError::IncorrectType {
                expected: "object or array",
            });
        };
        Ok(())
    })?;
    Ok(cur)
}
fn eval_at_path<'a, N: QueryNode<'a>>(mut cur: N, path: &str) -> Result<N, QueryError> {
    let compiled = CompiledJsonPath::parse(path)?;
    if !compiled.is_deterministic() {
        return Err(inv_path("non-deterministic JSONPath; use query_path()"));
    }
    for (seg_idx, seg) in compiled.segments().iter().enumerate() {
        cur = match seg {
            PathSegment::Field(key) => {
                if !cur.is_object() {
                    return Err(QueryError::IncorrectType { expected: "object" });
                }
                let hit = compiled
                    .known_key_at(seg_idx)
                    .and_then(|kk| cur.object_get_known(&kk))
                    .or_else(|| cur.object_get(key));
                hit.ok_or_else(|| QueryError::NoSuchField(String::from(key)))?
            }
            PathSegment::Index(idx) => {
                let len = if cur.is_array() {
                    cur.container_len()
                } else {
                    0
                };
                let u = usize::try_from(*idx)
                    .map_err(|_| QueryError::IndexOutOfBounds { index: 0, len })?;
                step_node_index(cur, u)?
            }
            _ => return Err(inv_path("non-deterministic JSONPath")),
        };
    }
    Ok(cur)
}
#[inline]
fn eval_wildcard<'a, N: QueryNode<'a>>(node: N, out: &mut Vec<N>) {
    if node.is_object() {
        node.push_object_values(out);
    } else if node.is_array() {
        node.push_array_values(out);
    }
}
fn step_field<'a, N: QueryNode<'a>>(node: N, key: &str, out: &mut Vec<N>) {
    if node.is_object() {
        out.extend(node.object_get(key));
    }
}
fn step_index<'a, N: QueryNode<'a>>(node: N, idx: isize, out: &mut Vec<N>) {
    if node.is_array() {
        out.extend(node.array_get_signed(idx));
    }
}
fn step_slice<'a, N: QueryNode<'a>>(
    node: N,
    start: Option<isize>,
    end: Option<isize>,
    step: isize,
    out: &mut Vec<N>,
) {
    node.push_array_slice(start, end, step, out);
}
fn eval_sel<'a, N: QueryNode<'a>>(node: N, sel: &PathSelector, out: &mut Vec<N>) {
    match sel {
        PathSelector::Field(key) => step_field(node, key, out),
        PathSelector::Index(idx) => step_index(node, *idx, out),
        PathSelector::Slice { start, end, step } => step_slice(node, *start, *end, *step, out),
        PathSelector::Wildcard => eval_wildcard(node, out),
    }
}
fn walk_descendants<'a, N: QueryNode<'a>>(root: N, stack: &mut Vec<N>, mut visit: impl FnMut(N)) {
    stack.clear();
    stack.push(root);
    while let Some(node) = stack.pop() {
        visit(node);
        let base = stack.len();
        eval_wildcard(node, stack);
        stack[base..].reverse();
    }
}
fn eval_node_segment<'a, N: QueryNode<'a>>(
    node: N,
    seg: &PathSegment,
    next: &mut Vec<N>,
    stack: &mut Vec<N>,
) {
    match seg {
        PathSegment::Field(k) => step_field(node, k, next),
        PathSegment::Index(i) => step_index(node, *i, next),
        PathSegment::Slice { start, end, step } => step_slice(node, *start, *end, *step, next),
        PathSegment::Wildcard => eval_wildcard(node, next),
        PathSegment::Union(sels) => sels.iter().for_each(|s| eval_sel(node, s, next)),
        PathSegment::RecursiveField(_)
        | PathSegment::RecursiveWildcard
        | PathSegment::RecursiveUnion(_) => node.eval_recursive(seg, next, stack),
    }
}
fn eval_compiled_query<'a, N: QueryNode<'a>>(root: N, path: &CompiledJsonPath) -> Vec<N> {
    let segs = path.segments();
    let (mut node, mut idx) = (root, 0usize);
    while idx < segs.len() {
        match &segs[idx] {
            PathSegment::Field(k) => {
                if !node.is_object() {
                    return Vec::new();
                }
                let ch = path
                    .known_key_at(idx)
                    .and_then(|kk| node.object_get_known(&kk))
                    .or_else(|| node.object_get(k));
                let Some(ch) = ch else {
                    return Vec::new();
                };
                node = ch;
            }
            PathSegment::Index(i) => {
                if !node.is_array() {
                    return Vec::new();
                }
                let Some(ch) = node.array_get_signed(*i) else {
                    return Vec::new();
                };
                node = ch;
            }
            _ => break,
        }
        idx += 1;
    }
    if idx == segs.len() {
        return vec![node];
    }
    const MAX_QUERY_RESULTS: usize = 1_000_000;
    let (mut cur, mut next, mut stack) = (vec![node], Vec::new(), Vec::new());
    for (rel_idx, seg) in segs[idx..].iter().enumerate() {
        let abs_idx = idx + rel_idx;
        next.clear();
        if matches!(seg, PathSegment::Wildcard) {
            let est: usize = cur.iter().map(|n| n.container_len_hint()).sum();
            next.reserve(est.min(MAX_QUERY_RESULTS));
        }
        if let PathSegment::Field(_) = seg
            && let Some(kk) = path.known_key_at(abs_idx)
        {
            for &n in &cur {
                if n.is_object() {
                    next.extend(n.object_get_known(&kk));
                    if next.len() >= MAX_QUERY_RESULTS {
                        break;
                    }
                }
            }
        } else {
            for &n in &cur {
                eval_node_segment(n, seg, &mut next, &mut stack);
                if next.len() >= MAX_QUERY_RESULTS {
                    next.truncate(MAX_QUERY_RESULTS);
                    break;
                }
            }
        }
        core::mem::swap(&mut cur, &mut next);
        if cur.is_empty() {
            break;
        }
    }
    cur
}
impl<'t, 'a> QueryNode<'t> for TapeValue<'t, 'a> {
    fn is_object(self) -> bool {
        TapeValue::is_object(&self)
    }
    fn is_array(self) -> bool {
        TapeValue::is_array(&self)
    }
    fn container_len(self) -> usize {
        TapeValue::len(&self)
    }
    fn object_get(self, key: &str) -> Option<Self> {
        TapeValue::get(&self, key)
    }
    fn array_get(self, index: usize) -> Option<Self> {
        TapeValue::get_index(&self, index)
    }
    fn push_object_values(self, out: &mut Vec<Self>) {
        out.extend(self.object_iter().map(|(_, v)| v));
    }
    fn push_array_values(self, out: &mut Vec<Self>) {
        out.extend(self.array_iter());
    }
    fn push_array_slice(
        self,
        start: Option<isize>,
        end: Option<isize>,
        step: isize,
        out: &mut Vec<Self>,
    ) {
        if !self.is_array() || step == 0 {
            return;
        }
        let len = self.container_len();
        if len == 0 {
            return;
        }
        if step > 0 {
            let len_i = len as isize;
            let norm = |idx: isize| if idx < 0 { len_i + idx } else { idx };
            let lo = norm(start.unwrap_or(0)).clamp(0, len_i) as usize;
            let hi = norm(end.unwrap_or(len_i)).clamp(0, len_i) as usize;
            if lo >= hi {
                return;
            }
            let step_u = step as usize;
            out.reserve((hi - lo).div_ceil(step_u));
            let mut target = lo;
            for (next_idx, v) in self.array_iter().enumerate() {
                if next_idx == target {
                    crate::bpath_prim::fast_push(out, v);
                    target = target.saturating_add(step_u);
                    if target >= hi {
                        break;
                    }
                }
            }
        } else {
            // Single O(N) collect of tape handles, then O(K) reverse slice indexing (eliminates O(N^2)).
            let all: Vec<Self> = self.array_iter().collect();
            for_each_slice_index(all.len(), start, end, step, |u| {
                crate::bpath_prim::fast_push(out, all[u]);
            });
        }
    }
}
impl<'t, 'a> TapeValue<'t, 'a> {
    crate::impl_methods!(
        pub fn at_pointer(&self, pointer: &str) -> Result<TapeValue<'t, 'a>, QueryError> => eval_pointer(*self, pointer);
        pub fn at_path(&self, path: &str) -> Result<TapeValue<'t, 'a>, QueryError> => eval_at_path(*self, path);
        pub fn query_path(&self, path: &str) -> Result<Vec<TapeValue<'t, 'a>>, QueryError> => Ok(self.query_compiled(&CompiledJsonPath::parse(path)?));
        pub fn query_compiled(&self, path: &CompiledJsonPath) -> Vec<TapeValue<'t, 'a>> => eval_compiled_query(*self, path);
    );
}
impl<'a> Tape<'a> {
    crate::impl_methods!(
        pub fn at_pointer(&self, pointer: &str) -> Result<TapeValue<'_, 'a>, QueryError> => self.root_or_err()?.at_pointer(pointer);
        pub fn at_path(&self, path: &str) -> Result<TapeValue<'_, 'a>, QueryError> => self.root_or_err()?.at_path(path);
        pub fn query_path(&self, path: &str) -> Result<Vec<TapeValue<'_, 'a>>, QueryError> => self.root_or_err()?.query_path(path);
    );
    fn root_or_err(&self) -> Result<TapeValue<'_, 'a>, QueryError> {
        self.try_root().ok_or(QueryError::IncorrectType {
            expected: "parsed root value",
        })
    }
    pub fn query_compiled(&self, path: &CompiledJsonPath) -> Vec<TapeValue<'_, 'a>> {
        self.try_root()
            .map_or_else(Vec::new, |r| r.query_compiled(path))
    }
}
macro_rules! impl_arena_query {
    ($ArenaTy:ident, $ValTy:ident, $CursorTy:ident, $obj_variant:path) => {
        #[derive(Clone, Copy)]
        struct $CursorTy<'a> {
            arena: &'a $ArenaTy,
            val: $ValTy,
        }
        impl<'a> QueryNode<'a> for $CursorTy<'a> {
            fn is_object(self) -> bool {
                self.val.is_object()
            }
            fn is_array(self) -> bool {
                self.val.is_array()
            }
            fn container_len(self) -> usize {
                self.val.len(self.arena)
            }
            fn object_get(self, key: &str) -> Option<Self> {
                self.val.get(self.arena, key).map(|val| Self {
                    arena: self.arena,
                    val,
                })
            }
            fn object_get_known(self, key: &KnownKey<'_>) -> Option<Self> {
                if let $obj_variant(obj_idx) = self.val {
                    self.arena
                        .object_get_known(obj_idx, key)
                        .map(|val| Self {
                            arena: self.arena,
                            val,
                        })
                } else {
                    None
                }
            }
            fn array_get(self, index: usize) -> Option<Self> {
                self.val.get_index(self.arena, index).map(|val| Self {
                    arena: self.arena,
                    val,
                })
            }
            fn push_object_values(self, out: &mut Vec<Self>) {
                if let $obj_variant(idx) = self.val {
                    out.extend(self.arena.object_iter(idx).map(|(_, val)| Self {
                        arena: self.arena,
                        val,
                    }));
                }
            }
            fn push_array_values(self, out: &mut Vec<Self>) {
                if let Some(elems) = self.val.as_array(self.arena) {
                    out.extend(elems.iter().map(|&val| Self {
                        arena: self.arena,
                        val,
                    }));
                }
            }
        }
        impl $ArenaTy {
            crate::impl_methods!(
                pub fn at_pointer(&self, val: $ValTy, pointer: &str) -> Result<$ValTy, QueryError> => eval_pointer($CursorTy { arena: self, val }, pointer).map(|c| c.val);
                pub fn at_pointer_root(&self, pointer: &str) -> Result<$ValTy, QueryError> => self.at_pointer(self.root(), pointer);
                pub fn at_path(&self, val: $ValTy, path: &str) -> Result<$ValTy, QueryError> => eval_at_path($CursorTy { arena: self, val }, path).map(|c| c.val);
                pub fn query_path(&self, val: $ValTy, path: &str) -> Result<Vec<$ValTy>, QueryError> => Ok(self.query_compiled(val, &CompiledJsonPath::parse(path)?));
            );
            pub fn query_compiled(&self, val: $ValTy, path: &CompiledJsonPath) -> Vec<$ValTy> {
                eval_compiled_query($CursorTy { arena: self, val }, path)
                    .into_iter()
                    .map(|c| c.val)
                    .collect()
            }
        }
    };
}
impl_arena_query!(FlatArena, FlatValue, FlatCursor, FlatValue::Object);
#[cfg(feature = "dom")]
impl_arena_query!(Arena, Value, ArenaCursor, Value::Object);
trait ForwardCursor<'a> {
    fn peek_byte(&mut self) -> Result<u8, JsonParseError>;
    fn seek_key(&mut self, key: &str) -> Result<bool, JsonParseError>;
    fn seek_index(&mut self, idx: usize) -> Result<(bool, usize), JsonParseError>;
}
macro_rules! impl_forward_cursor {
    ($Cur:ty, $Val:ident) => {
        impl<'a> ForwardCursor<'a> for $Cur {
            #[inline(always)]
            fn peek_byte(&mut self) -> Result<u8, JsonParseError> {
                $Val::from_cur(self).peek_byte().map(|(_, b)| b)
            }
            #[inline(always)]
            fn seek_key(&mut self, key: &str) -> Result<bool, JsonParseError> {
                $Val::from_cur(self).seek_object_key_forward(key)
            }
            #[inline(always)]
            fn seek_index(&mut self, idx: usize) -> Result<(bool, usize), JsonParseError> {
                $Val::from_cur(self).seek_array_index_forward(idx)
            }
        }
    };
}
impl_forward_cursor!(Ondemand<'a>, OndemandValue);
impl_forward_cursor!(LazyOndemand<'a>, LazyValue);
fn forward_step_field<'a>(cur: &mut impl ForwardCursor<'a>, key: &str) -> Result<(), QueryError> {
    if cur.peek_byte()? != b'{' {
        return Err(QueryError::IncorrectType { expected: "object" });
    }
    cur.seek_key(key)?
        .then_some(())
        .ok_or_else(|| QueryError::NoSuchField(String::from(key)))
}
fn forward_step_index<'a>(cur: &mut impl ForwardCursor<'a>, idx: usize) -> Result<(), QueryError> {
    if cur.peek_byte()? != b'[' {
        return Err(QueryError::IncorrectType { expected: "array" });
    }
    let (found, len) = cur.seek_index(idx)?;
    found
        .then_some(())
        .ok_or(QueryError::IndexOutOfBounds { index: idx, len })
}
fn forward_eval_pointer<'a>(
    cur: &mut impl ForwardCursor<'a>,
    pointer: &str,
) -> Result<(), QueryError> {
    walk_pointer_tokens(pointer, |tok| match cur.peek_byte()? {
        b'{' => forward_step_field(cur, tok),
        b'[' => forward_step_index(cur, parse_pointer_array_index(tok, None)?),
        _ => Err(QueryError::IncorrectType {
            expected: "object or array",
        }),
    })
}
fn forward_eval_compiled<'a>(
    cur: &mut impl ForwardCursor<'a>,
    path: &CompiledJsonPath,
    neg_msg: &'static str,
    non_det_msg: &'static str,
) -> Result<(), QueryError> {
    for seg in path.segments() {
        match seg {
            PathSegment::Field(key) => forward_step_field(cur, key)?,
            PathSegment::Index(idx) => {
                forward_step_index(cur, usize::try_from(*idx).map_err(|_| inv_path(neg_msg))?)?
            }
            _ => return Err(inv_path(non_det_msg)),
        }
    }
    Ok(())
}
macro_rules! impl_forward_query_entry {
    ($Val:ident, $neg_msg:expr, $nondet_msg:expr) => {
        impl<'c, 'a> $Val<'c, 'a> {
            pub fn at_pointer(self, pointer: &str) -> Result<$Val<'c, 'a>, QueryError> {
                let cur = self.into_inner();
                forward_eval_pointer(cur, pointer)?;
                Ok($Val::from_cur(cur))
            }
            pub fn at_path(self, path: &str) -> Result<$Val<'c, 'a>, QueryError> {
                self.at_compiled(&CompiledJsonPath::parse(path)?)
            }
            pub fn at_compiled(self, path: &CompiledJsonPath) -> Result<$Val<'c, 'a>, QueryError> {
                let cur = self.into_inner();
                forward_eval_compiled(cur, path, $neg_msg, $nondet_msg)?;
                Ok($Val::from_cur(cur))
            }
        }
    };
}
impl_forward_query_entry!(
    OndemandValue,
    "negative index unsupported on Ondemand::at_path",
    "non-deterministic JSONPath requires query_path()"
);
impl_forward_query_entry!(
    LazyValue,
    "negative index unsupported on LazyValue::at_path",
    "non-deterministic JSONPath requires for_each_at_path()"
);
impl<'c, 'a> LazyValue<'c, 'a> {
    pub fn at_field(self, key: &str) -> Result<LazyValue<'c, 'a>, QueryError> {
        let cur = self.into_inner();
        forward_step_field(cur, key)?;
        Ok(LazyValue::from_cur(cur))
    }
    pub fn for_each_at_path<F: FnMut(LazyValue<'_, 'a>) -> Result<(), JsonParseError>>(
        self,
        path: &str,
        f: F,
    ) -> Result<(), QueryError> {
        self.for_each_at_compiled(&CompiledJsonPath::parse(path)?, f)
    }
    pub fn for_each_at_compiled<F: FnMut(LazyValue<'_, 'a>) -> Result<(), JsonParseError>>(
        self,
        path: &CompiledJsonPath,
        mut f: F,
    ) -> Result<(), QueryError> {
        lazy_walk_compiled(
            self.into_inner(),
            path.segments(),
            path.has_non_deterministic,
            &mut f,
        )
    }
}
fn is_match_miss(err: &QueryError) -> bool {
    matches!(
        err,
        QueryError::NoSuchField(_)
            | QueryError::IndexOutOfBounds { .. }
            | QueryError::IncorrectType { .. }
    )
}
fn propagate_lazy_err(inner_err: Option<QueryError>, allow_miss: bool) -> Result<(), QueryError> {
    match inner_err {
        Some(err) if !(allow_miss && is_match_miss(&err)) => Err(err),
        _ => Ok(()),
    }
}
fn run_with_err(
    allow_miss: bool,
    f: impl FnOnce(&mut Option<QueryError>) -> Result<(), JsonParseError>,
) -> Result<(), QueryError> {
    let mut inner_err = None;
    f(&mut inner_err)?;
    propagate_lazy_err(inner_err, allow_miss)
}
fn record_lazy_err(slot: &mut Option<QueryError>, res: Result<(), QueryError>) -> bool {
    if let Err(err) = res
        && !is_match_miss(&err)
    {
        *slot = Some(err);
        return false;
    }
    true
}
fn lazy_walk_compiled<'a, F: FnMut(LazyValue<'_, 'a>) -> Result<(), JsonParseError>>(
    cur: &mut LazyOndemand<'a>,
    segs: &[PathSegment],
    allow_miss: bool,
    f: &mut F,
) -> Result<(), QueryError> {
    let Some((first, rest)) = segs.split_first() else {
        f(LazyValue::from_cur(cur))?;
        return Ok(());
    };
    let v = LazyValue::from_cur(&mut *cur);
    let (_, b) = v.peek_byte()?;
    let mut step = |child: LazyValue<'_, 'a>, slot: &mut Option<QueryError>, miss: bool| {
        Ok(record_lazy_err(
            slot,
            lazy_walk_compiled(child.into_inner(), rest, miss, f),
        ))
    };
    let wrong = |val: LazyValue<'_, 'a>, expected| {
        if allow_miss {
            val.skip()?;
            Ok(())
        } else {
            Err(QueryError::IncorrectType { expected })
        }
    };
    match first {
        PathSegment::Field(key) => {
            if b != b'{' {
                return wrong(v, "object");
            }
            let mut found = None;
            run_with_err(allow_miss, |slot| {
                found = v.find_field_with(key, |child| {
                    *slot = lazy_walk_compiled(child.into_inner(), rest, allow_miss, f).err();
                    Ok(())
                })?;
                Ok(())
            })?;
            if found.is_none() && !allow_miss {
                return Err(QueryError::NoSuchField(key.clone()));
            }
            Ok(())
        }
        PathSegment::Index(idx) => {
            if b != b'[' {
                return wrong(v, "array");
            }
            let Ok(target) = usize::try_from(*idx) else {
                return if allow_miss {
                    v.skip()?;
                    Ok(())
                } else {
                    Err(inv_path(
                        "negative index unsupported in LazyValue::for_each_at_path",
                    ))
                };
            };
            let (mut hit, mut seen) = (false, 0usize);
            run_with_err(allow_miss, |slot| {
                v.array_items(|idx_cur, child| {
                    seen = idx_cur + 1;
                    if idx_cur == target {
                        hit = true;
                        *slot = lazy_walk_compiled(child.into_inner(), rest, allow_miss, f).err();
                        return Ok(false);
                    }
                    Ok(true)
                })
            })?;
            if !hit && !allow_miss {
                return Err(QueryError::IndexOutOfBounds {
                    index: target,
                    len: seen,
                });
            }
            Ok(())
        }
        PathSegment::Wildcard => run_with_err(false, |slot| match b {
            b'[' => v.array_items(|_, child| step(child, slot, true)),
            b'{' => v.object_values(|child| step(child, slot, true)),
            _ => v.skip(),
        }),
        PathSegment::Slice {
            start,
            end,
            step: st,
        } => {
            if b != b'[' {
                v.skip()?;
                return Ok(());
            }
            if *st <= 0 || start.is_some_and(|x| x < 0) || end.is_some_and(|x| x < 0) {
                return Err(inv_path(
                    "negative slice bounds or non-positive step unsupported in streaming",
                ));
            }
            let (s_min, e_max, step_u) = (
                start.unwrap_or(0).max(0) as usize,
                end.map(|x| x.max(0) as usize),
                *st as usize,
            );
            run_with_err(false, |slot| {
                v.array_items(|i, child| {
                    if e_max.is_some_and(|e| i >= e) {
                        return Ok(false);
                    }
                    if i >= s_min && (i - s_min).is_multiple_of(step_u) {
                        return step(child, slot, true);
                    }
                    Ok(true)
                })
            })
        }
        PathSegment::RecursiveField(k) => lazy_walk_recursive(cur, Some(k), rest, 0, f),
        PathSegment::RecursiveWildcard => lazy_walk_recursive(cur, None, rest, 0, f),
        PathSegment::Union(_) | PathSegment::RecursiveUnion(_) => Err(inv_path(
            "union selectors require Tape/Arena/FlatArena::query_path",
        )),
    }
}
fn lazy_walk_recursive<'a, F: FnMut(LazyValue<'_, 'a>) -> Result<(), JsonParseError>>(
    cur: &mut LazyOndemand<'a>,
    target_key: Option<&str>,
    rest: &[PathSegment],
    depth: usize,
    f: &mut F,
) -> Result<(), QueryError> {
    if depth >= 128 {
        return Err(QueryError::ParseError(error_at_static(
            &[],
            0,
            "Nesting too deep",
        )));
    }
    let v = LazyValue::from_cur(&mut *cur);
    let (_, b) = v.peek_byte()?;
    run_with_err(false, |slot| {
        let mut visit_child =
            |c_cur: &mut LazyOndemand<'a>, hit: bool| -> Result<bool, JsonParseError> {
                let (_, cb) = LazyValue::from_cur(&mut *c_cur).peek_byte()?;
                let is_cont = cb == b'{' || cb == b'[';
                if hit {
                    let saved = is_cont.then(|| c_cur.save_cursor());
                    let ok = if rest.is_empty() {
                        record_lazy_err(
                            slot,
                            f(LazyValue::from_cur(&mut *c_cur)).map_err(QueryError::ParseError),
                        )
                    } else {
                        record_lazy_err(slot, lazy_walk_compiled(c_cur, rest, true, f))
                    };
                    if !ok {
                        return Ok(false);
                    }
                    if let Some(s) = saved {
                        c_cur.restore_cursor(s);
                    }
                }
                if is_cont {
                    return Ok(record_lazy_err(
                        slot,
                        lazy_walk_recursive(c_cur, target_key, rest, depth + 1, f),
                    ));
                }
                Ok(true)
            };
        match b {
            b'{' => v.object_entries(|k, child| {
                visit_child(
                    child.into_inner(),
                    target_key.is_none_or(|t| k.as_ref() == t),
                )
            }),
            b'[' => v.array_items(|_, child| visit_child(child.into_inner(), target_key.is_none())),
            _ => v.skip(),
        }
    })
}

// ---------------------------------------------------------------------------
// Zero-DOM Streaming JSONPath directly over Stage-1 TokenOndemand
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct TokenQueryNode<'c, 'a, 's> {
    od: &'c TokenOndemand<'a, 's>,
    tp: *const u32,
    err: &'c RefCell<Option<JsonParseError>>,
}

impl<'c, 'a, 's> TokenQueryNode<'c, 'a, 's> {
    #[inline(always)]
    fn note_err(self, e: JsonParseError) {
        let mut slot = self.err.borrow_mut();
        if slot.is_none() {
            *slot = Some(e);
        }
    }

    #[inline(always)]
    fn has_err(self) -> bool {
        self.err.borrow().is_some()
    }

    #[inline(always)]
    fn peek_first(self) -> Option<u8> {
        if self.has_err() {
            return None;
        }
        let mut sub = unsafe { self.od.fork_at(self.tp) };
        match sub.root().and_then(|v| v.peek_byte()) {
            Ok(b) => Some(b),
            Err(e) => {
                self.note_err(e);
                None
            }
        }
    }
}

impl<'c, 'a, 's> QueryNode<'c> for TokenQueryNode<'c, 'a, 's> {
    #[inline(always)]
    fn is_object(self) -> bool {
        self.peek_first() == Some(b'{')
    }

    #[inline(always)]
    fn is_array(self) -> bool {
        self.peek_first() == Some(b'[')
    }

    #[inline(always)]
    fn container_len_hint(self) -> usize {
        0
    }

    fn container_len(self) -> usize {
        if self.has_err() {
            return 0;
        }
        let mut sub = unsafe { self.od.fork_at(self.tp) };
        let res: Result<usize, JsonParseError> = (|| {
            let root = sub.root()?;
            match root.peek_byte()? {
                b'[' => {
                    let mut arr = root.array()?;
                    let mut n = 0usize;
                    while arr.skip_next()? {
                        n += 1;
                    }
                    Ok(n)
                }
                b'{' => {
                    let mut obj = root.object()?;
                    let mut kbuf = Vec::new();
                    let mut n = 0usize;
                    while let Some((_, v)) = obj.next_field_in(&mut kbuf)? {
                        n += 1;
                        v.skip();
                    }
                    Ok(n)
                }
                _ => Ok(0),
            }
        })();
        match res {
            Ok(n) => n,
            Err(e) => {
                self.note_err(e);
                0
            }
        }
    }

    fn object_get(self, key: &str) -> Option<Self> {
        if self.has_err() {
            return None;
        }
        let mut sub = unsafe { self.od.fork_at(self.tp) };
        let res: Result<Option<*const u32>, JsonParseError> = (|| {
            let root = sub.root()?;
            if root.peek_byte()? != b'{' {
                return Ok(None);
            }
            let mut obj = root.object()?;
            let mut hit = None;
            while let Some(v) = obj.try_find_field(key)? {
                hit = Some(v.tok_ptr());
                v.skip();
            }
            Ok(hit)
        })();
        match res {
            Ok(Some(tp)) => Some(Self { tp, ..self }),
            Ok(None) => None,
            Err(e) => {
                self.note_err(e);
                None
            }
        }
    }

    fn array_get(self, index: usize) -> Option<Self> {
        if self.has_err() {
            return None;
        }
        let mut sub = unsafe { self.od.fork_at(self.tp) };
        let res: Result<Option<*const u32>, JsonParseError> = (|| {
            let root = sub.root()?;
            if root.peek_byte()? != b'[' {
                return Ok(None);
            }
            let mut arr = root.array()?;
            for _ in 0..index {
                if !arr.skip_next()? {
                    return Ok(None);
                }
            }
            let Some(v) = arr.next_value()? else {
                return Ok(None);
            };
            let hit = v.tok_ptr();
            v.skip();
            Ok(Some(hit))
        })();
        match res {
            Ok(Some(tp)) => Some(Self { tp, ..self }),
            Ok(None) => None,
            Err(e) => {
                self.note_err(e);
                None
            }
        }
    }

    fn array_get_signed(self, idx: isize) -> Option<Self> {
        if idx >= 0 {
            return self.array_get(idx as usize);
        }
        let mut all = Vec::new();
        self.push_array_values(&mut all);
        resolve_array_index(idx, all.len()).map(|u| all[u])
    }

    fn push_object_values(self, out: &mut Vec<Self>) {
        if self.has_err() {
            return;
        }
        let mut sub = unsafe { self.od.fork_at(self.tp) };
        let res: Result<(), JsonParseError> = (|| {
            let root = sub.root()?;
            if root.peek_byte()? != b'{' {
                return Ok(());
            }
            let mut obj = root.object()?;
            let mut kbuf = Vec::new();
            while let Some((_, v)) = obj.next_field_in(&mut kbuf)? {
                out.push(Self {
                    tp: v.tok_ptr(),
                    ..self
                });
                v.skip();
            }
            Ok(())
        })();
        if let Err(e) = res {
            self.note_err(e);
        }
    }

    fn push_array_values(self, out: &mut Vec<Self>) {
        if self.has_err() {
            return;
        }
        let mut sub = unsafe { self.od.fork_at(self.tp) };
        let res: Result<(), JsonParseError> = (|| {
            let root = sub.root()?;
            if root.peek_byte()? != b'[' {
                return Ok(());
            }
            let mut arr = root.array()?;
            while let Some(v) = arr.next_value()? {
                out.push(Self {
                    tp: v.tok_ptr(),
                    ..self
                });
                v.skip();
            }
            Ok(())
        })();
        if let Err(e) = res {
            self.note_err(e);
        }
    }

    fn push_array_slice(
        self,
        start: Option<isize>,
        end: Option<isize>,
        step: isize,
        out: &mut Vec<Self>,
    ) {
        if step == 0 || !self.is_array() {
            return;
        }
        if step > 0 && start.is_none_or(|x| x >= 0) && end.is_none_or(|x| x >= 0) {
            let s_min = start.unwrap_or(0) as usize;
            let e_max = end.map(|x| x as usize);
            let step_u = step as usize;
            if e_max.is_some_and(|e| e <= s_min) {
                return;
            }
            let mut sub = unsafe { self.od.fork_at(self.tp) };
            let res: Result<(), JsonParseError> = (|| {
                let mut arr = sub.root()?.array()?;
                let mut i = 0usize;
                while let Some(v) = arr.next_value()? {
                    if e_max.is_some_and(|e| i >= e) {
                        v.skip();
                        break;
                    }
                    if i >= s_min && (i - s_min).is_multiple_of(step_u) {
                        out.push(Self {
                            tp: v.tok_ptr(),
                            ..self
                        });
                    }
                    v.skip();
                    i += 1;
                }
                Ok(())
            })();
            if let Err(e) = res {
                self.note_err(e);
            }
            return;
        }
        let mut all = Vec::new();
        self.push_array_values(&mut all);
        for_each_slice_index(all.len(), start, end, step, |u| out.push(all[u]));
    }
}

fn eval_ondemand_with<'a, F>(
    path: &CompiledJsonPath,
    od: &mut TokenOndemand<'a, '_>,
    visit: F,
) -> Result<(), JsonParseError>
where
    F: FnMut(TokenValue<'_, 'a, '_>) -> Result<(), JsonParseError>,
{
    #[cfg(all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ))]
    if crate::detect::bmi2_popcnt() {
        #[target_feature(enable = "bmi1,bmi2,lzcnt,popcnt")]
        unsafe fn run_bmi<'a, F>(
            path: &CompiledJsonPath,
            od: &mut TokenOndemand<'a, '_>,
            visit: F,
        ) -> Result<(), JsonParseError>
        where
            F: FnMut(TokenValue<'_, 'a, '_>) -> Result<(), JsonParseError>,
        {
            eval_ondemand_with_core(path, od, visit)
        }
        return unsafe { run_bmi(path, od, visit) };
    }
    eval_ondemand_with_core(path, od, visit)
}

#[inline(always)]
fn eval_ondemand_with_core<'a, F>(
    path: &CompiledJsonPath,
    od: &mut TokenOndemand<'a, '_>,
    mut visit: F,
) -> Result<(), JsonParseError>
where
    F: FnMut(TokenValue<'_, 'a, '_>) -> Result<(), JsonParseError>,
{
    let root_tp = od.tok_ptr();
    // Validate root framing (and reject trailing garbage after root) in one fast skip pass.
    {
        let mut framing = unsafe { od.fork_at(root_tp) };
        let _ = framing.root()?.raw_slice()?;
        framing.finish()?;
    }
    let err_cell = RefCell::new(None);
    let root_node = TokenQueryNode {
        od,
        tp: root_tp,
        err: &err_cell,
    };
    let hits = eval_compiled_query(root_node, path);
    if let Some(e) = err_cell.borrow_mut().take() {
        return Err(e);
    }
    for hit in hits {
        let mut sub = unsafe { od.fork_at(hit.tp) };
        let val = sub.root()?;
        visit(val)?;
    }
    Ok(())
}

impl CompiledJsonPath {
    /// Evaluate this compiled JSONPath directly over Stage-1 [`TokenOndemand`] without building
    /// a [`Tape`] or [`Arena`], invoking `visit` with an unread [`TokenValue`] at each match.
    ///
    /// Supports every JSONPath selector in [`CompiledJsonPath`] (`Field`, positive & negative
    /// `Index`, positive & negative `Slice`, `Wildcard`, `Union`, and `Recursive*`).
    pub fn for_each_ondemand<'a, F>(&self, input: &'a str, mut visit: F) -> Result<(), QueryError>
    where
        F: FnMut(TokenValue<'_, 'a, '_>) -> Result<(), JsonParseError>,
    {
        crate::pool::with_tls_scratch(|sc| {
            TokenOndemand::with_scratch(input, sc, |od| eval_ondemand_with(self, od, &mut visit))
        })
        .map_err(QueryError::ParseError)
    }

    /// Evaluate this compiled JSONPath directly over raw UTF-8 `bytes` with fused Stage-1 SIMD
    /// UTF-8 validation and zero [`Tape`]/[`Arena`] allocation.
    pub fn for_each_ondemand_bytes<'a, F>(
        &self,
        bytes: &'a [u8],
        mut visit: F,
    ) -> Result<(), QueryError>
    where
        F: FnMut(TokenValue<'_, 'a, '_>) -> Result<(), JsonParseError>,
    {
        crate::pool::with_tls_scratch(|sc| {
            TokenOndemand::with_bytes_scratch(bytes, sc, |od| {
                eval_ondemand_with(self, od, &mut visit)
            })
        })
        .map_err(QueryError::ParseError)
    }

    /// Evaluate this compiled JSONPath directly over `input` without building a [`Tape`] or
    /// [`Arena`], returning the exact borrowed `&'a str` JSON slice of every match.
    pub fn query_ondemand_raw<'a>(&self, input: &'a str) -> Result<Vec<&'a str>, QueryError> {
        let mut out = Vec::new();
        self.for_each_ondemand(input, |val| {
            out.push(val.raw_slice()?);
            Ok(())
        })?;
        Ok(out)
    }

    /// Evaluate this compiled JSONPath directly over raw UTF-8 `bytes` (with fused Stage-1 SIMD
    /// UTF-8 validation) without building a [`Tape`] or [`Arena`], returning borrowed `&'a str`
    /// JSON slices for all matches.
    pub fn query_ondemand_bytes_raw<'a>(
        &self,
        bytes: &'a [u8],
    ) -> Result<Vec<&'a str>, QueryError> {
        let mut out = Vec::new();
        self.for_each_ondemand_bytes(bytes, |val| {
            out.push(val.raw_slice()?);
            Ok(())
        })?;
        Ok(out)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "dom")]
    use crate::parse;
    use crate::{ParserScratch, parse_flat, parse_tape};
    #[test]
    fn rfc6901_spec_examples_match_across_all_models() {
        let doc = r#"{"foo":["bar","baz"],"":0,"a/b":1,"c%d":2,"e^f":3,"g|h":4,"i\\j":5,"k\"l":6," ":7,"m~n":8,"~1":9}"#;
        let (t, f) = (parse_tape(doc).unwrap(), parse_flat(doc).unwrap());
        #[cfg(feature = "dom")]
        let a = parse(doc).unwrap();
        let mut sc = ParserScratch::new();
        assert!(
            t.at_pointer("").unwrap().is_object() && f.at_pointer_root("").unwrap().is_object()
        );
        #[cfg(feature = "dom")]
        assert!(a.at_pointer_root("").unwrap().is_object());
        const CASES: &[(&str, Option<&str>, Option<i64>)] = &[
            ("/foo/0", Some("bar"), None),
            ("/", None, Some(0)),
            ("/a~1b", None, Some(1)),
            ("/c%d", None, Some(2)),
            ("/e^f", None, Some(3)),
            ("/g|h", None, Some(4)),
            ("/i\\j", None, Some(5)),
            ("/k\"l", None, Some(6)),
            ("/ ", None, Some(7)),
            ("/m~0n", None, Some(8)),
            ("/~01", None, Some(9)),
        ];
        for &(ptr, want_str, want_i64) in CASES {
            let (tv, fv) = (t.at_pointer(ptr).unwrap(), f.at_pointer_root(ptr).unwrap());
            let mut lazy = LazyOndemand::from_scratch(doc, &mut sc).unwrap();
            let lv = lazy.root().unwrap().at_pointer(ptr).unwrap();
            let mut od = Ondemand::from_scratch(doc, &mut sc).unwrap();
            let ov = od.root_lazy().unwrap().at_pointer(ptr).unwrap();
            if let Some(ws) = want_str {
                assert_eq!(
                    [
                        tv.as_str(),
                        fv.as_str(&f),
                        lv.as_str().unwrap().as_deref(),
                        ov.as_str().unwrap().as_deref()
                    ],
                    [Some(ws); 4],
                    "{ptr}"
                );
                #[cfg(feature = "dom")]
                assert_eq!(a.at_pointer_root(ptr).unwrap().as_str(&a), Some(ws));
            } else if let Some(wi) = want_i64 {
                assert_eq!(
                    [
                        tv.as_i64(),
                        fv.as_i64(),
                        lv.as_i64().unwrap(),
                        ov.as_number().unwrap().and_then(|n| n.as_i64())
                    ],
                    [Some(wi); 4],
                    "{ptr}"
                );
                #[cfg(feature = "dom")]
                assert_eq!(a.at_pointer_root(ptr).unwrap().as_i64(), Some(wi));
            }
            lazy.into_scratch(&mut sc);
        }
        for p in ["foo", "/a~2b", "/a~"] {
            assert!(
                matches!(t.at_pointer(p), Err(QueryError::InvalidPointer(_))),
                "{p}"
            );
        }
        assert!(matches!(
            t.at_pointer("/foo/01"),
            Err(QueryError::IncorrectType { .. })
        ));
        for p in ["/foo/-", "/foo/99"] {
            assert!(
                matches!(t.at_pointer(p), Err(QueryError::IndexOutOfBounds { .. })),
                "{p}"
            );
        }
        assert!(matches!(
            t.at_pointer("/missing"),
            Err(QueryError::NoSuchField(_))
        ));
    }
    #[test]
    fn jsonpath_wildcards_slices_unions_and_streaming_match() {
        let doc = r#"{"statuses":[{"id":10,"user":{"id_str":"u1","name":"alice"},"tags":["a","b","c"]},{"id":20,"user":{"name":"bob"}},{"id":30,"user":{"id_str":"u3","name":"carol"},"tags":["x","y"]}],"a.b":{"nested":[100,200,300]}}"#;
        let (t, f) = (parse_tape(doc).unwrap(), parse_flat(doc).unwrap());
        assert_eq!(
            t.at_path("$.statuses[2].user.id_str").unwrap().as_str(),
            Some("u3")
        );
        assert_eq!(
            f.at_path(f.root(), "$['a.b'].nested[1]").unwrap().as_i64(),
            Some(200)
        );
        #[cfg(feature = "dom")]
        {
            let a = parse(doc).unwrap();
            assert_eq!(
                a.at_path(a.root(), "$.statuses[0].id").unwrap().as_i64(),
                Some(10)
            );
            let ai: Vec<_> = a
                .query_path(a.root(), "$.statuses[*].user.id_str")
                .unwrap()
                .into_iter()
                .filter_map(|v| v.as_str(&a))
                .collect();
            assert_eq!(ai, vec!["u1", "u3"]);
        }
        assert_eq!(
            json_path_to_pointer("$.statuses[0]['a/b~c']").unwrap(),
            "/statuses/0/a~1b~0c"
        );
        assert!(json_path_to_pointer("$.statuses[*].id").is_err());
        let p = "$.statuses[*].user.id_str";
        let ts = |path| {
            t.query_path(path)
                .unwrap()
                .into_iter()
                .filter_map(|v| v.as_str())
                .collect::<Vec<_>>()
        };
        let fi: Vec<_> = f
            .query_path(f.root(), p)
            .unwrap()
            .into_iter()
            .filter_map(|v| v.as_str(&f))
            .collect();
        assert_eq!((ts(p), fi), (vec!["u1", "u3"], vec!["u1", "u3"]));
        let mut sc = ParserScratch::new();
        let (mut lazy, mut lazy_ids) = (
            LazyOndemand::from_scratch(doc, &mut sc).unwrap(),
            Vec::new(),
        );
        lazy.root()
            .unwrap()
            .for_each_at_path(p, |v| {
                if let Some(s) = v.as_str()? {
                    lazy_ids.push(s.into_owned());
                }
                Ok(())
            })
            .unwrap();
        lazy.finish().unwrap();
        assert_eq!(lazy_ids, ["u1", "u3"]);
        let ti = |path| {
            t.query_path(path)
                .unwrap()
                .into_iter()
                .filter_map(|v| v.as_i64())
                .collect::<Vec<_>>()
        };
        assert_eq!(ti("$['a.b'].nested[-1]"), [300]);
        assert_eq!(ti("$.statuses[0:3:2].id"), [10, 30]);
        assert_eq!(ti("$['a.b'].nested[2, 0]"), [300, 100]);
        assert_eq!(ts("$..name"), ["alice", "bob", "carol"]);
    }
    #[test]
    fn jsonpath_escapes_slice_whitespace_step_overflow_and_lazy_recursive() {
        assert!(CompiledJsonPath::parse("$['\\\u{00e9}']").is_err());
        let t = parse_tape(r#"{"arr":[10,20,30],"\u0061":1,"\uD83D\uDE00":"smile"}"#).unwrap();
        let qa = |p| {
            t.query_path(p)
                .unwrap()
                .into_iter()
                .filter_map(|v| v.as_i64())
                .collect::<Vec<_>>()
        };
        assert_eq!(t.at_path(r#"$['\u0061']"#).unwrap().as_i64(), Some(1));
        assert_eq!(qa("$.arr[ 0 : 3 : 2 ]"), [10, 30]);
        assert_eq!(
            t.at_path(r#"$['\uD83D\uDE00']"#).unwrap().as_str(),
            Some("smile")
        );
        assert_eq!(qa("$.arr[0:3:9007199254740991]"), [10]);
        for bad_int in [
            "$[+1]",
            "$[01]",
            "$[-0]",
            "$[-01]",
            "$[9007199254740992]",
            "$[-9007199254740992]",
            "$.arr[0:3:9223372036854775807]",
        ] {
            assert!(
                matches!(
                    CompiledJsonPath::parse(bad_int),
                    Err(QueryError::InvalidPath(_))
                ),
                "{bad_int}"
            );
        }
        for bad_str in [r#"$['a\"b']"#, r#"$["a\'b"]"#, "$[\"a\nb\"]", "$['a\x01b']"] {
            assert!(
                matches!(
                    CompiledJsonPath::parse(bad_str),
                    Err(QueryError::InvalidPath(_))
                ),
                "{bad_str}"
            );
        }
        assert!(CompiledJsonPath::parse(r#"$['a\'b']"#).is_ok());
        assert!(CompiledJsonPath::parse(r#"$["a\"b"]"#).is_ok());
        let deep_doc = format!("{{\"a\":{}1{}}}", "[".repeat(130), "]".repeat(130));
        let mut sc = ParserScratch::new();
        let mut lazy = LazyOndemand::from_scratch(&deep_doc, &mut sc).unwrap();
        assert!(
            lazy.root()
                .unwrap()
                .for_each_at_path("$..a", |_| Ok(()))
                .is_err()
        );
        let nested = r#"{"a":{"a":{"b":1},"c":{"a":{"b":2}}},"x":[3,{"y":4}]}"#;
        let run_i64 = |path: &str| {
            let (mut out, mut lazy) = (Vec::new(), LazyOndemand::new(nested).unwrap());
            lazy.root()
                .unwrap()
                .for_each_at_path(path, |v| {
                    if let Some(n) = v.as_i64()? {
                        out.push(n);
                    }
                    Ok(())
                })
                .unwrap();
            out
        };
        assert_eq!(
            (run_i64("$..a.b"), run_i64("$..*")),
            (vec![1, 2], vec![1, 2, 3, 4])
        );
    }

    #[test]
    fn zero_dom_ondemand_jsonpath_matches_tape_across_all_selectors() {
        let doc = r#"{"store":{"book":[{"category":"ref","price":8.95,"tags":["a","b"]},{"category":"fic","price":12.99,"tags":["c"]},{"category":"sci","price":22.5,"tags":["d","e","f"]}],"bicycle":{"color":"red","price":19.95}},"dup":{"k":1,"k":2}}"#;
        let tape = parse_tape(doc).unwrap();
        let queries = [
            "$",
            "$.store.bicycle.color",
            "$.store.book[0].price",
            "$.store.book[-1].category",
            "$.store.book[0:2].category",
            "$.store.book[::-1].category",
            "$.store.book[-2:].price",
            "$.store.book[*].tags[-1]",
            "$.store['bicycle','book']",
            "$.store.book[0,2].price",
            "$..price",
            "$..tags[*]",
            "$..['color','category']",
            "$.dup.k",
            "$.nonexistent.path",
        ];
        for q in queries {
            let compiled = CompiledJsonPath::parse(q).unwrap();
            let tape_hits: Vec<String> = tape
                .root()
                .query_compiled(&compiled)
                .into_iter()
                .map(|v| v.to_json_string())
                .collect();
            let od_hits = compiled.query_ondemand_raw(doc).unwrap();
            assert_eq!(od_hits, tape_hits, "mismatch on query {q}");
            let od_byte_hits = compiled.query_ondemand_bytes_raw(doc.as_bytes()).unwrap();
            assert_eq!(od_byte_hits, tape_hits, "bytes mismatch on query {q}");
        }

        // Rejects invalid UTF-8 and trailing garbage
        let cp = CompiledJsonPath::parse("$.a").unwrap();
        assert!(cp.query_ondemand_bytes_raw(b"{\"a\":\"\xFF\"}").is_err());
        assert!(cp.query_ondemand_raw(r#"{"a":1} trailing"#).is_err());
    }
}
