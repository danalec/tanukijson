// SPDX-License-Identifier: AGPL-3.0-only

//! JSON parser & serializer entry points (RFC 8259 compliant, `#![no_std] + alloc` and `std`).
//!
//! Parsing delegates to [`super::index_parser`]; serialization uses the internal `serialize` engine.
#[cfg(feature = "dom")]
use super::index_parser::parse_indexed;
#[cfg(feature = "dom")]
use super::value::{Arena, Value};
use alloc::string::String;
#[cfg(feature = "dom")]
use alloc::vec::Vec;
use core::fmt;
/// Syntax or validation error produced by the JSON parsers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JsonParseError {
    pub message: String,
    pub line: usize,
    pub col: usize,
}
impl fmt::Display for JsonParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "JSON parse error at line {} col {}: {}",
            self.line, self.col, self.message
        )
    }
}
impl core::error::Error for JsonParseError {}
/// Parse `input` into an owned [`Arena`].
#[cfg(feature = "dom")]
pub fn parse(input: &str) -> Result<Arena, JsonParseError> {
    parse_indexed(input)
}
#[cfg(feature = "dom")]
macro_rules! serialize_entry {
    ($fn_str:ident, $fn_into:ident, $pretty:literal) => {
        pub fn $fn_str(v: Value, arena: &Arena) -> String {
            let mut out = Vec::new();
            $fn_into(v, arena, &mut out);
            // SAFETY: every byte appended is ASCII JSON syntax or valid UTF-8 from `arena`.
            unsafe { String::from_utf8_unchecked(out) }
        }
        pub fn $fn_into(v: Value, arena: &Arena, out: &mut Vec<u8>) {
            out.clear();
            crate::serialize::serialize_arena_into::<$pretty>(v, arena, out);
        }
    };
}
#[cfg(feature = "dom")]
serialize_entry!(to_string, to_string_into, false);
#[cfg(feature = "dom")]
serialize_entry!(to_string_pretty, to_string_pretty_into, true);
/// Serialize `v` directly into `w` in 64 KiB chunks without materializing a full `String`.
#[cfg(all(feature = "dom", feature = "std"))]
#[cfg_attr(docsrs, doc(cfg(all(feature = "dom", feature = "std"))))]
pub fn to_writer<W: std::io::Write>(v: Value, arena: &Arena, w: W) -> std::io::Result<()> {
    crate::serialize::serialize_arena_to_writer::<false, W>(v, arena, w)
}
/// Pretty-print `v` directly into `w` in 64 KiB chunks.
#[cfg(all(feature = "dom", feature = "std"))]
#[cfg_attr(docsrs, doc(cfg(all(feature = "dom", feature = "std"))))]
pub fn to_writer_pretty<W: std::io::Write>(v: Value, arena: &Arena, w: W) -> std::io::Result<()> {
    crate::serialize::serialize_arena_to_writer::<true, W>(v, arena, w)
}
#[cfg(feature = "dom")]
fn to_string_par_impl<const PRETTY: bool>(v: Value, arena: &Arena) -> String {
    let n = v.len(arena);
    let threads = crate::pool::effective_threads();
    if threads <= 1 || n < 64 || (n < 1024 && arena.size_hint() < 262_144) {
        return if PRETTY {
            to_string_pretty(v, arena)
        } else {
            to_string(v, arena)
        };
    }
    let num_chunks = (threads * 2).min(n / 16).max(2);
    let step = n.div_ceil(num_chunks);
    let pool = crate::pool::global_pool();
    let chunks: Vec<Vec<u8>> = match v {
        Value::Array(idx) => {
            let items = arena.get_array(idx);
            let n_chunks = items.len().div_ceil(step);
            pool.par_map_indexed(n_chunks, 2, &|cidx, _: &mut ()| {
                let s = cidx * step;
                let e = (s + step).min(items.len());
                let mut part = Vec::with_capacity((e - s) * 16);
                for (j, &item) in items[s..e].iter().enumerate() {
                    if PRETTY {
                        part.extend_from_slice(if s + j == 0 { b"[\n  " } else { b",\n  " });
                    } else {
                        part.push(if s + j == 0 { b'[' } else { b',' });
                    }
                    crate::serialize::serialize_arena_into_indented::<PRETTY>(
                        item,
                        arena,
                        usize::from(PRETTY),
                        &mut part,
                    );
                }
                if e == items.len() {
                    part.extend_from_slice(if PRETTY { b"\n]" } else { b"]" });
                }
                part
            })
        }
        Value::Object(idx) => {
            let (ks, vs) = arena.object_entries(idx);
            let n_chunks = ks.len().div_ceil(step);
            pool.par_map_indexed(n_chunks, 2, &|cidx, _: &mut ()| {
                let s = cidx * step;
                let e = (s + step).min(ks.len());
                let mut part = Vec::with_capacity((e - s) * 24);
                for j in 0..(e - s) {
                    if PRETTY {
                        part.extend_from_slice(if s + j == 0 { b"{\n  " } else { b",\n  " });
                    } else {
                        part.push(if s + j == 0 { b'{' } else { b',' });
                    }
                    let key_s = arena.get_string(ks[s + j] as usize);
                    let mut raw = crate::serialize::RawBuf::new(&mut part, key_s.len() + 8);
                    unsafe { crate::serialize::write_quoted_mode::<true, 0>(&mut raw, key_s) };
                    raw.finish();
                    if PRETTY {
                        part.push(b' ');
                    }
                    crate::serialize::serialize_arena_into_indented::<PRETTY>(
                        vs[s + j],
                        arena,
                        usize::from(PRETTY),
                        &mut part,
                    );
                }
                if e == ks.len() {
                    part.extend_from_slice(if PRETTY { b"\n}" } else { b"}" });
                }
                part
            })
        }
        _ => {
            return if PRETTY {
                to_string_pretty(v, arena)
            } else {
                to_string(v, arena)
            };
        }
    };
    crate::index_parser::par_join_json(chunks)
}
/// Parallel compact serializer over top-level container children using [`crate::pool::global_pool`].
#[cfg(feature = "dom")]
pub fn to_string_par(v: Value, arena: &Arena) -> String {
    to_string_par_impl::<false>(v, arena)
}
/// Parallel pretty-printed serializer over top-level container children using [`crate::pool::global_pool`].
#[cfg(feature = "dom")]
pub fn to_string_pretty_par(v: Value, arena: &Arena) -> String {
    to_string_par_impl::<true>(v, arena)
}
#[cfg(all(test, feature = "dom"))]
mod tests {
    use super::super::value::Value;
    use super::*;
    use alloc::string::ToString;
    fn ok(s: &str) -> Arena {
        parse(s).unwrap()
    }
    #[test]
    fn test_null() {
        assert_eq!(ok("null").root(), Value::Null);
    }
    #[test]
    fn test_bool() {
        assert_eq!(
            (ok("true").root(), ok("false").root()),
            (Value::Bool(true), Value::Bool(false))
        );
    }
    #[test]
    fn test_number() {
        #[allow(clippy::approx_constant)]
        let pi = 3.14;
        for (src, want) in [
            ("42", Value::I64(42)),
            ("-42", Value::I64(-42)),
            ("3.14", Value::num(pi)),
            ("1e10", Value::num(1e10)),
            ("1.5e-3", Value::num(1.5e-3)),
        ] {
            assert_eq!(ok(src).root(), want);
        }
    }
    #[test]
    fn test_string() {
        for (doc, want) in [
            ("\"hello\"", "hello"),
            ("\"hello\\nworld\"", "hello\nworld"),
            ("\"\\u0041\"", "A"),
        ] {
            let a = ok(doc);
            assert_eq!(a.root().as_str(&a), Some(want));
        }
    }
    #[test]
    fn test_array() {
        let (a, b) = (ok("[1, 2, 3]"), ok("[1, \"two\", true, null]"));
        assert_eq!((a.root().len(&a), b.root().len(&b)), (3, 4));
    }
    #[test]
    fn test_object() {
        let (a, b) = (ok("{\"name\": \"Alice\"}"), ok("{\"a\": 1, \"b\": 2}"));
        assert_eq!(
            a.root().get(&a, "name").and_then(|v| v.as_str(&a)),
            Some("Alice")
        );
        assert_eq!(
            (
                b.root().get(&b, "a").and_then(|v| v.as_number()),
                b.root().get(&b, "b").and_then(|v| v.as_number())
            ),
            (Some(1.0), Some(2.0))
        );
    }
    #[test]
    fn test_nested() {
        let a = ok("{\"arr\": [1, 2, {\"x\": 3}]}");
        assert_eq!(
            a.root()
                .get(&a, "arr")
                .and_then(|v| v.as_array(&a))
                .unwrap()[2]
                .get(&a, "x")
                .and_then(|v| v.as_number()),
            Some(3.0)
        );
    }
    #[test]
    fn test_errors() {
        for bad in ["", "nul", "{\"a\":}", "[1,]", "01"] {
            assert!(parse(bad).is_err(), "{bad}");
        }
    }
    #[test]
    fn test_serialize() {
        let a = ok("{\"name\":\"Alice\",\"age\":30}");
        assert_eq!(ok(&to_string(a.root(), &a)).root(), a.root());
    }
    #[test]
    fn unicode_survives_as_a_value_and_through_a_round_trip() {
        const CASES: &[(&str, &str)] = &[
            ("latin accents", "café naïve"),
            ("cjk", "日本語テキスト"),
            ("astral emoji", "\u{1F3AF} target"),
            (
                "zwj sequence",
                "\u{1F468}\u{200D}\u{1F469}\u{200D}\u{1F467}",
            ),
            ("skin tone modifier", "\u{1F44D}\u{1F3FD}"),
            ("combining acute", "e\u{0301}cole"),
            ("mixed script", "Ω≈ç√ ∑ ≪ 汉字 café"),
            ("bmp above ascii", "Ⱥ\u{FFFF}"),
            ("escaped astral", "\u{1F3AF}"),
            ("tilde over n", "\u{0303}n"),
            ("rtl text", "مرحبا שלום"),
            ("supplementary plane edge", "\u{10FFFF}"),
        ];
        for &(name, want) in CASES {
            let a =
                parse(&alloc::format!("[\"{want}\"]")).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(
                a.root().as_array(&a).unwrap()[0].as_str(&a),
                Some(want),
                "{name}"
            );
            assert_eq!(ok(&to_string(a.root(), &a)).root(), a.root(), "{name}");
        }
        let wk = ok("{\"\u{1F3AF}\":\"Ⱥ\"}");
        assert_eq!(
            wk.root().get(&wk, "\u{1F3AF}").and_then(|v| v.as_str(&wk)),
            Some("Ⱥ")
        );
        for (doc, want) in [
            ("[\"café \\u65e5\\u672c \u{1F3AF}\"]", "café 日本 \u{1F3AF}"),
            ("[\"\\uD83C\\uDFAF\"]", "\u{1F3AF}"),
        ] {
            let a = ok(doc);
            assert_eq!(a.root().as_array(&a).unwrap()[0].as_str(&a), Some(want));
        }
    }
    #[test]
    fn pretty_objects_reparse() {
        let a = ok("{\"version\":8,\"nested\":{\"x\":1}}");
        let s = to_string_pretty(a.root(), &a);
        assert!(ok(&s).root() == a.root() && s.contains("\"version\": 8"));
    }
    #[test]
    fn test_serialize_pretty() {
        let a = ok("[1, 2, 3]");
        assert!(to_string_pretty(a.root(), &a).contains('\n'));
    }
    #[test]
    fn test_roundtrip() {
        const INPUTS: &[&str] = &[
            "null",
            "true",
            "false",
            "42",
            "-3.14",
            "\"hello\"",
            "[1, 2, 3]",
            "{\"a\": 1}",
            "{\"arr\": [1, 2], \"obj\": {\"x\": 1}}",
        ];
        for input in INPUTS {
            let p = ok(input);
            assert_eq!(p.root(), ok(&to_string(p.root(), &p)).root());
        }
    }
    #[test]
    fn test_unicode_surrogate() {
        let a = ok("\"\\uD83D\\uDE00\"");
        assert_eq!(a.root().as_str(&a), Some("\u{1F600}"));
    }
    #[test]
    fn legacy_parser_still_works() {
        let a = ok("{\"a\":1,\"b\":[true,null]}");
        assert_eq!(a.strings(), &["a".to_string(), "b".to_string()]);
        assert_eq!(
            (a.object_len(0), a.object_get(0, "a")),
            (2, Some(Value::I64(1)))
        );
        assert_eq!(
            a.object_get(0, "b").unwrap().as_array(&a).unwrap(),
            &[Value::Bool(true), Value::Null]
        );
    }
    #[test]
    fn duplicate_key_keeps_last_value() {
        let a = ok(r#"{"a":1,"a":2}"#);
        assert_eq!(
            (a.root().get(&a, "a").unwrap().as_number(), a.strings()),
            (Some(2.0), &["a".to_string()][..])
        );
    }
    #[test]
    fn to_writer_and_par_match_to_string() {
        let mut s = String::from("[");
        for i in 0..1_200 {
            if i > 0 {
                s.push(',');
            }
            s.push_str(&alloc::format!("{{\"id\":{i},\"name\":\"item_{i}\"}}"));
        }
        s.push(']');
        let a = parse(&s).unwrap();
        let want = to_string(a.root(), &a);
        let want_p = to_string_pretty(a.root(), &a);
        assert_eq!(to_string_par(a.root(), &a), want);
        assert_eq!(to_string_pretty_par(a.root(), &a), want_p);
        #[cfg(feature = "std")]
        {
            let (mut w1, mut w2) = (Vec::new(), Vec::new());
            to_writer(a.root(), &a, &mut w1).unwrap();
            to_writer_pretty(a.root(), &a, &mut w2).unwrap();
            assert_eq!(String::from_utf8(w1).unwrap(), want);
            assert_eq!(String::from_utf8(w2).unwrap(), want_p);
        }
    }
}
