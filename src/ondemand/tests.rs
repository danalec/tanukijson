// SPDX-License-Identifier: AGPL-3.0-only

//! Differential oracle tests: Ondemand / LazyOndemand parity against Arena.
use super::{KeyChoker, LazyOndemand, Ondemand, for_each_ndjson_lazy_batch};
use crate::ParserScratch;
#[cfg(feature = "dom")]
use crate::parser::{parse, to_string};
#[cfg(feature = "dom")]
use crate::value::Value as ArenaValue;
#[cfg(feature = "dom")]
use std::{format, string::String, vec::Vec};
#[cfg(feature = "dom")]
fn lazy_accepts(doc: &str) -> bool {
    Ondemand::new(doc)
        .is_ok_and(|mut od| od.root().is_ok_and(|r| r.skip().is_ok()) && od.finish().is_ok())
}
#[cfg(feature = "dom")]
fn lazy_compact(doc: &str) -> String {
    let mut od = Ondemand::new(doc).unwrap();
    let s = od.root().unwrap().to_compact_string().unwrap();
    od.finish().unwrap();
    s
}
#[cfg(feature = "dom")]
#[test]
fn the_two_walks_reject_the_same_documents() {
    const BAD: &[&str] = &[
        "",
        "   ",
        "{",
        "[",
        "{\"a\"",
        "{\"a\":}",
        "{\"a\" 1}",
        "{\"a\": 1 \"b\": 2}",
        "{\"a\": 1,}",
        "[1,]",
        "[1 2]",
        "[1,,2]",
        "\"unterminated",
        "{\"a\": \"bad \\q escape\"}",
        "{\"a\": \"dangling \\",
        "{\"a\": \"\\u12\"}",
        "{\"a\": \"\\uD800\"}",
        "{\"a\": \"\\uD800x\"}",
        "{\"a\": \"\\uDC00\"}",
        "{\"a\": 01}",
        "{\"a\": 1.}",
        "{\"a\": .1}",
        "{\"a\": +1}",
        "{\"a\": 1e}",
        "{\"a\": True}",
        "{\"a\": Null}",
        "{\"a\": tru}",
        "{\"a\": nul}",
        "{\"a\": nulll}",
        "tru",
        "nulll",
        "{} {}",
        "[] []",
        "12 34",
        "\"ok\" \"extra\"",
        "01",
        "1.",
        "1e999",
    ];
    const GOOD: &[&str] = &[
        "null",
        "true",
        "false",
        "0",
        "-0",
        "-0.0",
        "[]",
        "{}",
        "  {\"a\": [1, 2, {\"b\": \"c\"}]}  ",
        "{\"\\u0041\": \"\\ud83d\\ude00\"}",
        "[[[[[[[[[[1]]]]]]]]]]",
    ];
    for doc in BAD {
        assert!(parse(doc).is_err() && !lazy_accepts(doc), "{doc:?}");
    }
    for doc in GOOD {
        assert!(parse(doc).is_ok() && lazy_accepts(doc), "{doc:?}");
    }
}
#[cfg(feature = "dom")]
#[test]
fn raw_control_characters_in_strings_are_rejected_by_both() {
    let doc = "{\"a\": \"tab\there\"}";
    assert!(parse(doc).is_err() && !lazy_accepts(doc));
}
#[cfg(feature = "dom")]
#[test]
fn nesting_depth_agrees_at_the_boundary() {
    let deep = |n: usize| "[".repeat(n) + &"]".repeat(n);
    assert!(parse(&deep(128)).is_ok() && lazy_accepts(&deep(128)));
    assert!(parse(&deep(129)).is_err() && !lazy_accepts(&deep(129)));
}
#[cfg(feature = "dom")]
#[test]
fn the_walk_validates_values_the_consumer_never_reads() {
    let doc = "{\"a\": 1, \"b\": 01}";
    assert!(parse(doc).is_err() && Ondemand::new(doc).unwrap().root().is_err());
}
#[cfg(feature = "dom")]
#[test]
fn scalar_values_round_trip_identically() {
    const DOCS: &[&str] = &[
        "null",
        "true",
        "false",
        "0",
        "-0",
        "3.5",
        "1e3",
        "1E-2",
        "12345678901234567890",
        "\"\"",
        "\"plain\"",
        "\"with \\\"quotes\\\"\"",
        "\"escapes \\\" \\\\ \\/ \\b \\f \\n \\r \\t\"",
        "\"unicode \\u0041\\u00e9\\u20ac\"",
        "\"emoji \\ud83d\\ude00 surrogate pair\"",
        "\"héllo wörld\"",
        "[]",
        "{}",
        "[1, [2, [3]]]",
        "{\"a\": {\"b\": {\"c\": [1, 2, 3]}}}",
    ];
    for doc in DOCS {
        let arena = parse(doc).unwrap();
        assert_eq!(
            lazy_compact(doc),
            to_string(arena.root(), &arena),
            "{doc:?}"
        );
    }
}
#[cfg(feature = "dom")]
#[test]
fn find_key_returns_the_last_duplicate_like_object_get() {
    let cases = [
        (
            "{\"k\": {\"v\": 1}, \"x\": 9, \"k\": {\"v\": 2}}",
            "k",
            Some("{\"v\":2}"),
        ),
        ("{\"a\": 1, \"\\u0061\": 2}", "a", Some("2")),
        ("{\"a\\u0062\": 7}", "ab", Some("7")),
        ("{\"a\\u0062\": 7}", "zz", None),
        ("[1, 2]", "a", None),
        ("42", "a", None),
    ];
    for (doc, key, want) in cases {
        let (arena, mut od, mut out) = (parse(doc).unwrap(), Ondemand::new(doc).unwrap(), None);
        let hit = od
            .root()
            .unwrap()
            .find_key(key, |v| {
                out = Some(v.to_compact_string()?);
                Ok(())
            })
            .unwrap();
        let got = hit.then_some(out).flatten();
        assert_eq!(got.as_deref(), want);
        assert_eq!(
            got,
            arena.root().get(&arena, key).map(|v| to_string(v, &arena))
        );
    }
}
#[test]
fn lookup_type_mismatches_are_none_not_errors() {
    let mut od =
        Ondemand::new("{\"s\": \"text\", \"n\": 1, \"b\": true, \"o\": {}, \"arr\": []}").unwrap();
    let mut kinds = Vec::new();
    od.root()
        .unwrap()
        .object_entries(|k, v| {
            kinds.push(format!("{k}:{}", v.as_str()?.is_some()));
            Ok(true)
        })
        .unwrap();
    assert_eq!(
        kinds,
        ["s:true", "n:false", "b:false", "o:false", "arr:false"]
    );
    let (mut od2, mut nums) = (
        Ondemand::new("{\"a\": [1, \"x\", 2.5, true, 3]}").unwrap(),
        Vec::new(),
    );
    od2.root()
        .unwrap()
        .find_key("a", |arr| {
            arr.array_items(|_, it| {
                nums.push(it.as_u64()?);
                Ok(true)
            })
        })
        .unwrap();
    assert_eq!(nums, [Some(1), None, None, None, Some(3)]);
}
#[cfg(feature = "dom")]
#[test]
fn array_items_agree_with_the_arena() {
    let doc = "{\"shape\": [4096, 1024, 0, 17], \"other\": 1}";
    let arena = parse(doc).unwrap();
    let want: Vec<_> = arena
        .root()
        .get(&arena, "shape")
        .unwrap()
        .as_array(&arena)
        .unwrap()
        .iter()
        .map(|v| v.as_u64())
        .collect();
    let (mut od, mut got) = (Ondemand::new(doc).unwrap(), Vec::new());
    od.root()
        .unwrap()
        .find_key("shape", |arr| {
            arr.array_items(|_, it| {
                got.push(it.as_u64()?);
                Ok(true)
            })
        })
        .unwrap();
    assert_eq!(got, want);
}
#[test]
fn raw_returns_the_exact_source_bytes() {
    let (mut od, mut raws) = (
        Ondemand::new("{ \"a\" :  [1, 2] , \"b\": \"x\" }").unwrap(),
        Vec::new(),
    );
    od.root()
        .unwrap()
        .object_entries(|_, v| {
            raws.push(String::from(v.raw()?));
            Ok(true)
        })
        .unwrap();
    assert_eq!(raws, ["[1, 2]", "\"x\""]);
}
#[cfg(feature = "dom")]
#[test]
fn key_order_is_intern_rank_not_source_order() {
    for (doc, want) in [
        ("{\"b\": {\"x\": 1}, \"a\": 2, \"x\": 3}", ["b", "x", "a"]),
        ("{\"m\": {\"k\": 1}, \"j\": 2, \"k\": 3}", ["m", "k", "j"]),
        (
            "{\"one\": 1, \"two\": 2, \"three\": 3}",
            ["one", "two", "three"],
        ),
    ] {
        let arena = parse(doc).unwrap();
        let ArenaValue::Object(idx) = arena.root() else {
            panic!("not object")
        };
        let ak: Vec<_> = arena
            .object_iter(idx)
            .map(|(k, _)| arena.get_string(k).to_string())
            .collect();
        let (mut od, mut collected) = (Ondemand::new(doc).unwrap(), Vec::<String>::new());
        od.root()
            .unwrap()
            .object_entries(|k, v| {
                v.skip()?;
                let name = k.into_owned();
                if !collected.contains(&name) {
                    collected.push(name);
                }
                Ok(true)
            })
            .unwrap();
        let keys: Vec<&str> = collected.iter().map(String::as_str).collect();
        let ranks = od.first_string_positions(&keys);
        let mut order: Vec<usize> = (0..collected.len()).collect();
        order.sort_by_key(|&i| ranks[i]);
        let lk: Vec<_> = order.into_iter().map(|i| collected[i].clone()).collect();
        assert_eq!(ak, want);
        assert_eq!(lk, want);
    }
}
#[cfg(feature = "dom")]
#[test]
fn compact_serialisation_reproduces_rank_order_and_dedupe() {
    for (doc, exact) in [
        (
            "{\"b\": {\"x\": 1}, \"a\": 2, \"x\": 3}",
            Some("{\"b\":{\"x\":1},\"x\":3,\"a\":2}"),
        ),
        ("{\"z\": 1, \"a\": 2, \"z\": 3}", None),
        (
            "{\"o\": {\"inner\": 1, \"x\": 2, \"inner\": 3}, \"a\": 0}",
            None,
        ),
    ] {
        let arena = parse(doc).unwrap();
        let want = to_string(arena.root(), &arena);
        if let Some(ex) = exact {
            assert_eq!(want, ex);
        }
        assert_eq!(lazy_compact(doc), want);
    }
}
#[test]
fn the_lazy_walk_never_panics_on_mutation() {
    let corpus = vec![
        (
            "valid-object",
            b"{\"a\": [1, \"two\", {\"b\": null}], \"c\": 3.5}".to_vec(),
        ),
        (
            "valid-string",
            b"\"esc \\u0041 \\ud83d\\ude00 \\\" \\\\\"".to_vec(),
        ),
        ("valid-num", b"-12.5e+7".to_vec()),
        ("truncated", b"{\"a\": [1, 2".to_vec()),
        ("garbage", b"\x00\x01\x02{\"a\"".to_vec()),
    ];
    crate::fuzzkit::assert_never_panics(corpus, 1500, "ondemand", |data| {
        if let Ok(text) = core::str::from_utf8(data)
            && let Ok(mut od) = Ondemand::new(text)
        {
            if let Ok(root) = od.root() {
                let _ = root.to_compact_string();
            }
            let _ = od.finish();
        }
    });
}
#[test]
fn root_lazy_and_key_choker_skip_unvisited_subtrees() {
    let doc = r#"{"ignored":{"a":01,"deep":[1,2,3]},"wanted":{"dtype":"F32","shape":[4,8],"skip":[9,9]},"extra":123,"also_wanted\u0021":"ok"}"#;
    let (choker, sub, mut sc) = (
        KeyChoker::new(&["wanted", "also_wanted!"]),
        KeyChoker::new(&["dtype", "shape"]),
        ParserScratch::new(),
    );
    let mut od = Ondemand::from_scratch(doc, &mut sc).unwrap();
    let (mut got_dtype, mut got_also) = (None, None);
    od.root_lazy()
        .unwrap()
        .object_entries_choked(&choker, |slot, _, v| {
            if slot == 0 {
                v.object_entries_choked(&sub, |ss, _, sv| {
                    if ss == 0 {
                        got_dtype = sv.as_str()?.map(|c| c.into_owned());
                    }
                    Ok(true)
                })?;
            } else if slot == 1 {
                got_also = v.as_str()?.map(|c| c.into_owned());
            }
            Ok(true)
        })
        .unwrap();
    od.finish().unwrap();
    od.into_scratch(&mut sc);
    assert_eq!(
        (got_dtype.as_deref(), got_also.as_deref()),
        (Some("F32"), Some("ok"))
    );
}
#[test]
fn lazy_find_field_with_and_early_exit_keep_array_cursor_aligned() {
    let doc = r#"{"items":[{"skip":[1,2,{"z":3}],"id":"a","rest":{"deep":9}},{"id":"b","tail":true},{"other":1}]}"#;
    let (mut sc, mut ids) = (ParserScratch::new(), Vec::new());
    let mut od = LazyOndemand::from_scratch(doc, &mut sc).unwrap();
    od.root()
        .unwrap()
        .find_field_with("items", |arr| {
            arr.array_items(|_, item| {
                ids.push(
                    item.find_field_with("id", |v| v.as_str().map(|o| o.map(|c| c.into_owned())))?
                        .flatten(),
                );
                Ok(true)
            })
        })
        .unwrap();
    od.finish().unwrap();
    assert_eq!(
        ids,
        [Some(String::from("a")), Some(String::from("b")), None]
    );
}
#[test]
fn lazy_bitmask_cursor_matches_ondemand_and_skips_subtrees() {
    let doc = r#"{"ignored":{"a":01,"deep":[1,2,{"x":9}]},"wanted":{"dtype":"F32","shape":[4,8],"skip":[9,9]},"extra":123,"asset":{"version":"2.0","name":"test"},"also_wanted\u0021":"ok"}"#;
    let (choker, sub, mut sc) = (
        KeyChoker::new(&["wanted", "asset", "also_wanted!"]),
        KeyChoker::new(&["dtype", "shape"]),
        ParserScratch::new(),
    );
    let mut od = LazyOndemand::from_scratch(doc, &mut sc).unwrap();
    let (mut dtype, mut dims, mut asset, mut also) = (None, Vec::new(), None, None);
    od.root()
        .unwrap()
        .object_entries_choked(&choker, |slot, _, v| {
            match slot {
                0 => v.object_entries_choked(&sub, |ss, _, mut sv| {
                    if ss == 0 {
                        dtype = sv.as_str()?.map(|c| c.into_owned());
                    } else if sv.is_array()? {
                        sv.array_items(|_, it| {
                            if let Some(u) = it.as_u64()? {
                                dims.push(u);
                            }
                            Ok(true)
                        })?;
                    }
                    Ok(true)
                })?,
                1 => asset = Some(v.to_compact_string()?),
                2 => also = v.as_str()?.map(|c| c.into_owned()),
                _ => {}
            }
            Ok(true)
        })
        .unwrap();
    od.finish().unwrap();
    od.into_scratch(&mut sc);
    assert_eq!(
        (
            dtype.as_deref(),
            dims.as_slice(),
            asset.as_deref(),
            also.as_deref()
        ),
        (
            Some("F32"),
            &[4, 8][..],
            Some(r#"{"version":"2.0","name":"test"}"#),
            Some("ok")
        )
    );
}
#[test]
fn lazy_key_lookup_handles_escapes_and_literal_backslash_targets() {
    let doc = r#"{"a":1,"ab":2,"a\\b":3,"k\"z":4,"esc\nkey":"hit","other":"ignore\\me"}"#;
    let mut od = LazyOndemand::new(doc).unwrap();
    let got = od
        .root()
        .unwrap()
        .find_field_with("esc\nkey", |v| {
            v.as_str().map(|c| c.map(|s| s.into_owned()))
        })
        .unwrap()
        .flatten();
    assert_eq!(got.as_deref(), Some("hit"));
    for (k, want) in [("a\\\\b", None), ("a\\b", Some(Some(3)))] {
        let mut lz = LazyOndemand::new(doc).unwrap();
        assert_eq!(
            lz.root()
                .unwrap()
                .find_field_with(k, |v| v.as_i64())
                .unwrap(),
            want
        );
    }
}
#[test]
fn to_compact_string_rejects_malformed_and_deep_nesting_without_panic() {
    let deep = "[".repeat(130) + &"]".repeat(130);
    for bad in ["foo", "{\"a\":foo}", "True", "False", "Null", deep.as_str()] {
        assert!(
            Ondemand::new(bad)
                .and_then(|mut o| o.root()?.to_compact_string())
                .is_err(),
            "{bad}"
        );
        assert!(
            LazyOndemand::new(bad)
                .and_then(|mut l| l.root()?.to_compact_string())
                .is_err(),
            "{bad}"
        );
    }
}
#[test]
fn key_choker_clean_escaped_backslash_targets_and_end_of_buffer() {
    let doc = r#"{"skip":"no","u\u0073er":1,"id_str":"99","a":"b"}"#;
    let (choker, mut od, mut got_user, mut got_id) = (
        KeyChoker::new(&["user", "id_str"]),
        LazyOndemand::new(doc).unwrap(),
        None,
        None,
    );
    od.root()
        .unwrap()
        .object_entries_choked(&choker, |slot, _, v| {
            match slot {
                0 => got_user = v.as_u64()?,
                1 => got_id = v.as_str()?.map(|c| c.into_owned()),
                _ => {}
            }
            Ok(true)
        })
        .unwrap();
    od.finish().unwrap();
    assert_eq!((got_user, got_id.as_deref()), (Some(1), Some("99")));

    let one = KeyChoker::new(&["user"]);
    let (mut od_eof, mut hit) = (LazyOndemand::new(r#"{"user":9}"#).unwrap(), None);
    od_eof
        .root()
        .unwrap()
        .object_entries_choked(&one, |slot, _, v| {
            if slot == 0 {
                hit = v.as_u64()?;
            }
            Ok(true)
        })
        .unwrap();
    assert_eq!(hit, Some(9));

    let bs_choker = KeyChoker::new(&["a\\b"]);
    let (mut od_bs, mut bs_hit) = (LazyOndemand::new(r#"{"x":1,"a\\b":7}"#).unwrap(), None);
    od_bs
        .root()
        .unwrap()
        .object_entries_choked(&bs_choker, |_, _, v| {
            bs_hit = v.as_u64()?;
            Ok(true)
        })
        .unwrap();
    assert_eq!(bs_hit, Some(7));

    let mut od_ctrl = LazyOndemand::new("{\"ig\x01nore\":1,\"user\":2}").unwrap();
    assert!(
        od_ctrl
            .root()
            .unwrap()
            .object_entries_choked(&one, |_, _, _| Ok(true))
            .is_err()
    );
}
#[test]
fn read_u64_fast_path_and_validation_match_numparse() {
    let valid_u64 = [
        ("0", Some(0)),
        ("1", Some(1)),
        ("42", Some(42)),
        ("123  \n\t ", Some(123)),
        ("9999999999999999999", Some(9_999_999_999_999_999_999)),
        ("18446744073709551615", Some(u64::MAX)),
        ("18446744073709551616", None),
        ("-1", None),
        ("1.5", None),
        ("1e3", Some(1000)),
        ("1e21", None),
        ("\"abc\"", None),
        ("true", None),
        ("null", None),
        ("{}", None),
    ];
    for &(doc, want) in &valid_u64 {
        assert_eq!(
            LazyOndemand::new(doc)
                .unwrap()
                .root()
                .unwrap()
                .as_u64()
                .unwrap(),
            want,
            "{doc}"
        );
        assert_eq!(
            Ondemand::new(doc)
                .unwrap()
                .root()
                .unwrap()
                .as_u64()
                .unwrap(),
            want,
            "{doc}"
        );
        let wrapped = format!("{{\"v\":{doc}}}");
        let mut lz = LazyOndemand::new(&wrapped).unwrap();
        let mut got = None;
        lz.root()
            .unwrap()
            .find_field_with("v", |v| {
                got = v.as_u64()?;
                Ok(())
            })
            .unwrap();
        assert_eq!(got, want, "{wrapped}");
    }
    for bad in ["01", "12abc", "-"] {
        assert!(
            LazyOndemand::new(bad)
                .and_then(|mut o| o.root()?.as_u64())
                .is_err(),
            "{bad}"
        );
        assert!(
            Ondemand::new(bad)
                .and_then(|mut o| o.root()?.as_u64())
                .is_err(),
            "{bad}"
        );
    }
}
#[test]
fn slim_bitmasks_bs_block_bits_parity_and_escaped_boundary_keys() {
    use crate::json_scan::{SlimBitmasks, scan_slim_bitmasks_into, scan_slim_bitmasks_scalar_into};
    let mut rng = 0x9e37_79b9_7f4a_7c15u64;
    for len in [0usize, 1, 63, 64, 65, 4095, 4096, 4097, 8192] {
        let mut buf = vec![b'a'; len];
        for b in &mut buf {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            *b = match (rng & 7) as u8 {
                0 => b'"',
                1 => b'\\',
                2 => b'{',
                3 => b'}',
                4 => b':',
                5 => b' ',
                _ => b'x',
            };
        }
        let (mut simd, mut scalar) = (SlimBitmasks::new(), SlimBitmasks::new());
        scan_slim_bitmasks_into(&buf, &mut simd);
        scan_slim_bitmasks_scalar_into(&buf, &mut scalar);
        assert_eq!(simd, scalar, "len={len}");
    }
    let prefix = " ".repeat(4080);
    let doc = format!(
        "{prefix}{{\"k\\\\1\":\"a\\\\b\",\"\\u0069d\":42,\"pad\":\"{}\",\"tag\":7}}",
        "z".repeat(120)
    );
    let ch = KeyChoker::new(&["id", "tag"]);
    let (mut id, mut tag) = (None, None);
    let mut lz = LazyOndemand::new(&doc).unwrap();
    lz.root()
        .unwrap()
        .object_entries_choked(&ch, |slot, _, v| {
            match slot {
                0 => id = v.as_u64()?,
                1 => tag = v.as_u64()?,
                _ => {}
            }
            Ok(true)
        })
        .unwrap();
    assert_eq!((id, tag), (Some(42), Some(7)));
}
#[test]
fn for_each_ndjson_lazy_batch_streams_windows_and_handles_edge_cases() {
    let mut nd = String::new();
    let mut exp_sum = 0u64;
    for i in 0..9000u64 {
        nd.push_str(&format!(
            "{{\"id\":{},\"ok\":true,\"pad\":\"aaaaaaaaaaaa\"}}\r\n\n",
            i
        ));
        exp_sum += i;
    }
    assert!(nd.len() > 280 * 1024);
    let ch = KeyChoker::new(&["id"]);
    let (mut sc, mut got_sum, mut count) = (ParserScratch::new(), 0u64, 0usize);
    for_each_ndjson_lazy_batch(&nd, &mut sc, |doc| {
        doc.object_entries_choked(&ch, |_, _, v| {
            got_sum += v.as_u64()?.unwrap();
            count += 1;
            Ok(false)
        })?;
        Ok(true)
    })
    .unwrap();
    assert_eq!((count, got_sum), (9000, exp_sum));

    let prims = "1\n\r\n\"hi\"\ntrue\n{\"skip\":1}\n99\n";
    let mut seen = Vec::new();
    for_each_ndjson_lazy_batch(prims, &mut sc, |v| {
        seen.push(String::from(v.raw()?));
        Ok(true)
    })
    .unwrap();
    assert_eq!(seen, ["1", "\"hi\"", "true", "{\"skip\":1}", "99"]);

    let mut early = 0usize;
    for_each_ndjson_lazy_batch(prims, &mut sc, |_| {
        early += 1;
        Ok(early < 2)
    })
    .unwrap();
    assert_eq!(early, 2);

    assert!(
        for_each_ndjson_lazy_batch("{\"a\":1}\n\"unterminated", &mut sc, |_| Ok(true)).is_err()
    );

    let mut raw = Vec::new();
    for i in 0..800u64 {
        raw.extend_from_slice(
            format!(
                "{{\"id\":{i},\"label\":\"café 日本語😀_{i}\",\"pad\":\"0123456789abcdef0123456789abcdef\"}}"
            )
            .as_bytes(),
        );
        raw.push(b'\n');
    }
    assert!(raw.len() > 48 * 1024);
    let (mut b_sum, mut b_cnt) = (0u64, 0usize);
    super::for_each_ndjson_lazy_batch_bytes(&raw, &mut sc, |doc| {
        doc.object_entries_choked(&ch, |_, _, v| {
            b_sum += v.as_u64()?.unwrap();
            b_cnt += 1;
            Ok(false)
        })?;
        Ok(true)
    })
    .unwrap();
    assert_eq!((b_cnt, b_sum), (800, (0..800u64).sum()));
    assert!(
        super::for_each_ndjson_lazy_batch_bytes(b"   \n\x80\n", &mut sc, |_| Ok(true)).is_err()
    );
    let mut bad = raw;
    bad.extend_from_slice(b"{\"id\":1,\"bad\":\"\xFF\"}\n");
    assert!(super::for_each_ndjson_lazy_batch_bytes(&bad, &mut sc, |_| Ok(true)).is_err());
}
