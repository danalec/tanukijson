// SPDX-License-Identifier: AGPL-3.0-only

//! Tesla Valve (diodic) JSON acceleration layer.
//!
//! ```rust
//! use tanukijson::tesla::{build_query512, build_sig512, JsonMask, NibblePrefilter};
//!
//! let doc = br#"{"id":2,"status":"error","msg":"timeout"}"#;
//! let q = build_query512(r#""status":"error""#).unwrap();
//! assert!(build_sig512(doc).contains_query(&q));
//! let pf = NibblePrefilter::new(br#""status":"error""#).unwrap();
//! let mask = JsonMask::literal(br#""status":"error""#).unwrap();
//! assert!(pf.matches(doc));
//! assert_eq!(mask.count_decided_lines(doc), 1);
//! ```
pub mod mask;
pub mod ngram;
pub mod pack;
pub mod prefilter;
pub mod store;
pub use crate::bitmask_tape::{
    BitmaskPredicate, BitmaskPredicateTape, IteDag, IteNode, KleeneBool, KleeneMask64,
    Op as BitmaskOp, PredicateConstraints, TermId, Val as BitmaskVal,
};
pub use mask::{
    AndMask, ByteClass, DEFAULT_PAR_CHUNK_BYTES, DocProbeOutcome, JsonMask, LineMatch, MaskBranch,
    NumericRangeOp, compile_nibble_cover, extract_f64_after_key, extract_i64_after_key,
    extract_str_after_key, extract_u64_after_key, is_doc_prefilter_literal,
};
pub use ngram::{JsonSig512, build_query512, build_query512_any, build_sig512};
pub use pack::{
    DEFAULT_BLOCK_BYTES, DEFAULT_PACK_SIZE, DocMeta, MAX_EXTENT_GAP, Manifest, PackHeader,
    PackPlan, PackRecord, UNIT_BYTES, Unit, cut_units, merge_buckets, prune_by_ngram,
    prune_by_ngram_any_soa, prune_by_ngram_conj_soa, prune_by_ngram_fuzzy_soa,
    prune_by_ngram_quorum_soa,
};
pub use prefilter::{
    NibblePrefilter, count_newlines_simd, is_pure_ascii_simd, memchr_byte, memchr_newline,
};
pub use store::{
    NdjsonUnit, PackBuilder, PackError, PackQueryStats, PackStore, cut_ndjson_units,
    scan_ndjson_lazy, scan_ndjson_lazy_par, scan_ndjson_mask_count, scan_ndjson_mask_count_par,
    scan_ndjson_mask_slice, scan_ndjson_mask_slice_par, scan_ndjson_slice, scan_ndjson_slice_par,
    scan_ndjson_tape, scan_ndjson_tape_par,
};
#[cfg(test)]
mod tests {
    use super::*;
    use std::vec::Vec;
    #[test]
    fn ngram_and_prefilter_zero_false_negatives() {
        let docs = [
            r#"{"id":1,"status":"ok","msg":"all good"}"#,
            r#"{"id":2,"status":"error","msg":"disk timeout on nvme0"}"#,
            r#"{"id":3,"status":"warn","msg":"retrying"}"#,
            r#"{"id":4,"status":"error","msg":"checksum mismatch"}"#,
        ];
        let (q, pf) = (
            build_query512(r#""status":"error""#).unwrap(),
            NibblePrefilter::new(br#""status":"error""#).unwrap(),
        );
        let h = |f: &dyn Fn(&[u8]) -> bool| {
            docs.iter()
                .enumerate()
                .filter(|(_, d)| f(d.as_bytes()))
                .map(|(i, _)| i)
                .collect::<Vec<_>>()
        };
        assert_eq!(
            (
                h(&|d| build_sig512(d).contains_query(&q)),
                h(&|d| pf.matches(d))
            ),
            (std::vec![1, 3], std::vec![1, 3])
        );
    }
    #[test]
    fn memchr_newline_matches_scalar_across_lengths() {
        for len in [0, 1, 15, 16, 31, 32, 33, 63, 64, 65, 130] {
            let mut b = std::vec![b'a'; len];
            assert_eq!(memchr_newline(&b), None);
            assert_eq!(prefilter::memrchr_newline(&b), None);
            if len > 0 {
                b[0] = b'\n';
                assert_eq!(prefilter::memrchr_newline(&b), Some(0));
                b[0] = b'a';
                b[len - 1] = b'\n';
                assert_eq!(memchr_newline(&b), Some(len - 1));
                assert_eq!(prefilter::memrchr_newline(&b), Some(len - 1));
                b[len / 2] = b'\n';
                assert_eq!(memchr_newline(&b), Some(len / 2));
                assert_eq!(prefilter::memrchr_newline(&b), Some(len - 1));
            }
        }
    }
    #[test]
    fn pack_prune_and_cut_units_skips_holes_above_threshold() {
        let q = build_query512("needle").unwrap();
        let mk = |doc_id, offset, length, t: &[u8]| {
            (
                DocMeta {
                    doc_id,
                    pack_id: 0,
                    flags_and_pad: 0,
                    offset,
                    length,
                },
                build_sig512(t),
            )
        };
        let pairs = std::vec![
            mk(0, 0, 100, br#"{"v":"needle_0"}"#),
            mk(1, 100, 70_000, br#"{"v":"nothing"}"#),
            mk(2, 70_100, 100, br#"{"v":"needle_2"}"#)
        ];
        let meta: Vec<_> = pairs.iter().map(|p| p.0).collect();
        let ngrams: Vec<_> = pairs.iter().map(|p| p.1).collect();
        let (kept, pruned) = prune_by_ngram(std::vec![0, 1, 2], &ngrams, Some(&q));
        assert_eq!(
            (
                kept.as_slice(),
                pruned,
                cut_units(&kept, &[0, 2], &meta)
                    .iter()
                    .map(|u| u.len)
                    .sum::<u64>()
            ),
            (&[0u32, 2][..], 1, 200)
        );
    }
    mod store_tests {
        use super::*;
        use std::fmt::Write as _;
        use std::string::String;
        fn cls(pfx: &[u8], tail: &[ByteClass]) -> MaskBranch {
            let mut t: Vec<_> = pfx.iter().map(|&b| ByteClass::byte(b)).collect();
            t.extend_from_slice(tail);
            MaskBranch::from_classes(&t).unwrap()
        }
        fn alt_mask() -> JsonMask {
            JsonMask::from_branches(
                std::vec![
                    MaskBranch::literal(br#""status":"error""#).unwrap(),
                    MaskBranch::literal(br#""incident":"sev1-nvme""#).unwrap(),
                    cls(
                        br#""region":"eu-west-"#,
                        &[ByteClass::ascii_digit(), ByteClass::byte(b'"')]
                    )
                ],
                true,
            )
            .unwrap()
        }
        fn tape_id(l: &str, sc: &mut crate::ParserScratch) -> Option<u64> {
            let mut tp = crate::Tape::with_capacity(8, 32);
            crate::parse_tape_into(l, sc, &mut tp).ok()?;
            tp.root().get("id").and_then(|v| v.as_u64())
        }
        fn is_err(l: &[u8]) -> u8 {
            u8::from(
                NibblePrefilter::new(br#""status":"error""#)
                    .unwrap()
                    .matches(l),
            )
        }
        fn bpack(nd: &[u8], m: &str, blk: usize, cf: fn(&[u8]) -> u8) -> PackStore {
            let mut pb = PackBuilder::new();
            pb.set_target_pack_size(64 * 1024);
            match m {
                "perdoc" => pb.add_ndjson(nd),
                "blocks" => pb.add_ndjson_blocks(nd, blk),
                _ => pb.add_ndjson_clustered(nd, blk, cf),
            }
            pb.finish()
        }
        #[test]
        fn scan_ndjson_and_pack_query_roundtrip() {
            let (mut nd, mut exp) = (String::new(), Vec::new());
            for i in 0..5_000u64 {
                let st = if i % 50 == 7 {
                    exp.push(i);
                    "error"
                } else {
                    "ok"
                };
                let _ = writeln!(nd, "{{\"id\":{i},\"status\":\"{st}\",\"val\":{i}}}");
            }
            let (pf, ch) = (
                NibblePrefilter::new(br#""status":"error""#).unwrap(),
                crate::KeyChoker::new(&["id"]),
            );
            let got = scan_ndjson_slice(&nd, Some(&pf), |line, sc| {
                let mut od = crate::ondemand::Ondemand::from_scratch(line, sc).ok()?;
                let mut id = None;
                let _ = od.root_lazy().ok()?.object_entries_choked(&ch, |_, _, v| {
                    id = v.as_u64()?;
                    Ok(false)
                });
                od.into_scratch(sc);
                id
            });
            let store = bpack(nd.as_bytes(), "perdoc", 0, is_err);
            let (gp, st) = store
                .query(
                    build_query512(r#""status":"error""#).as_ref(),
                    Some(&pf),
                    |l, _, sc| tape_id(l, sc),
                )
                .unwrap();
            assert!(got == exp && gp == exp && st.pruned_docs > 4_000);
        }
        #[test]
        fn json_mask_and_clustered_blocks_match_naive_parse() {
            let (mut nd, mut exp_e, mut exp_a) = (String::new(), Vec::new(), Vec::new());
            for i in 0..4_000u64 {
                let (err, code) = (i % 200 == 17, if i % 500 == 3 { 503 } else { 200 });
                if err {
                    exp_e.push(i);
                }
                if err || (500..=599).contains(&code) {
                    exp_a.push(i);
                }
                let _ = writeln!(
                    nd,
                    "{{\"id\":{i},\"status\":\"{}\",\"code\":{code},\"msg\":\"plain\"}}",
                    if err { "error" } else { "ok" }
                );
            }
            let mut non = nd.as_bytes()[..128].to_vec();
            non[40] = 0xC3;
            assert!(is_pure_ascii_simd(nd.as_bytes()) && !is_pure_ascii_simd(&non));
            let m_err = JsonMask::literal(br#""status":"error""#).unwrap();
            let sid = |m: &JsonMask| {
                scan_ndjson_mask_slice(&nd, m, |l, _, _| {
                    extract_u64_after_key(l.as_bytes(), br#""id":"#)
                })
            };
            let m_alt = JsonMask::from_branches(
                std::vec![
                    MaskBranch::literal(br#""status":"error""#).unwrap(),
                    cls(br#""code":5"#, &[ByteClass::ascii_digit(); 2])
                ],
                true,
            )
            .unwrap();
            assert_eq!(
                (
                    scan_ndjson_mask_count(&nd, &m_err),
                    sid(&m_err),
                    sid(&m_alt)
                ),
                (exp_e.len(), exp_e.clone(), exp_a)
            );
            let store = bpack(nd.as_bytes(), "clustered", 16 * 1024, is_err);
            let (mut gb, st) = store
                .block_query(
                    build_query512(r#""status":"error""#).as_ref(),
                    Some(&m_err),
                    |l, _, loc, sc| {
                        assert!(loc.is_pure_ascii() && loc.is_ndjson_block());
                        tape_id(l, sc)
                    },
                )
                .unwrap();
            gb.sort_unstable();
            assert!(gb == exp_e && st.bytes_read < st.total_pack_bytes / 10);
        }
        #[test]
        fn pack_store_roundtrip_and_determinism() {
            let mut nd = String::new();
            for i in 0..3_000u64 {
                let _ = writeln!(
                    nd,
                    "{{\"id\":{i},\"status\":\"{}\",\"service\":\"edge-{}\",\"latency\":{}}}",
                    if i % 40 == 3 { "error" } else { "ok" },
                    i % 8,
                    (i * 19) % 1000
                );
            }
            for m in ["perdoc", "blocks", "clustered"] {
                let s1 = bpack(nd.as_bytes(), m, 8 * 1024, is_err);
                let s2 = PackStore::from_parts(
                    &s1.encode_manifest(),
                    s1.packs_in_memory().unwrap().to_vec(),
                )
                .unwrap();
                assert_eq!(s1.encode_manifest(), s2.encode_manifest(), "{m}");
                assert_eq!(s1.packs_in_memory(), s2.packs_in_memory(), "{m}");
            }
        }
        #[test]
        fn pack_block_query_any_matches_unpruned_and_prunes_blocks() {
            let (mut nd, mut exp) = (String::new(), Vec::new());
            for i in 0..4_000u64 {
                let (st, inc, eu) = (
                    if i % 250 == 11 { "error" } else { "ok" },
                    if (1200..1240).contains(&i) {
                        "sev1-nvme"
                    } else {
                        "none"
                    },
                    i % 333 == 5,
                );
                if st == "error" || inc == "sev1-nvme" || eu {
                    exp.push(i);
                }
                let _ = writeln!(
                    nd,
                    "{{\"id\":{i},\"status\":\"{st}\",\"incident\":\"{inc}\",\"region\":\"{}\"}}",
                    if eu { "eu-west-1" } else { "us-east-1" }
                );
            }
            let ma = alt_mask();
            let sigs = ma.to_query_sigs512().unwrap();
            let store = bpack(nd.as_bytes(), "clustered", 8 * 1024, |l| {
                u8::from(alt_mask().matches(l))
            });
            let run = |s: &[_]| {
                let (mut ids, st) = store
                    .block_query_any(s, Some(&ma), |l, _, _, _| {
                        extract_u64_after_key(l.as_bytes(), br#""id":"#)
                    })
                    .unwrap();
                ids.sort_unstable();
                (ids, st)
            };
            let ((gp, st), (gu, _)) = (run(&sigs), run(&[]));
            assert_eq!((&gp, &gu), (&exp, &exp));
            assert!(st.pruned_docs > 0 && st.bytes_read < st.total_pack_bytes / 2);
        }
        #[test]
        fn pack_store_rejects_path_traversal_and_forged_ascii_flag() {
            let mk = |f: &str, cl, crc, length, sig| Manifest {
                packs: std::vec![PackRecord {
                    pack_id: 0,
                    filename: String::from(f),
                    doc_count: 1,
                    content_len: cl,
                    content_crc32: crc
                }],
                docs_meta: std::vec![DocMeta {
                    doc_id: 0,
                    pack_id: 0,
                    flags_and_pad: DocMeta::FLAG_PURE_ASCII,
                    offset: 0,
                    length,
                }],
                ngrams: std::vec![sig],
            };
            let bad = build_sig512(br#"{"id":1}"#);
            let err = PackStore::from_parts(
                &mk("../escape.tvj", 0, pack::crc32_ieee(&[]), 0, bad).encode(),
                std::vec![Vec::new()],
            )
            .unwrap_err();
            assert!(matches!(
                err,
                PackError::InvalidData(ref m) if m == "invalid pack filename"
            ));

            let raw = [0xFF, 0xFE, b'a', b'b'];
            let crc = pack::crc32_ieee(&raw);
            let mut pb = Vec::new();
            PackHeader {
                pack_id: 0,
                doc_count: 1,
                content_len: 4,
                content_crc32: crc,
            }
            .extend(&mut pb);
            pb.extend_from_slice(&raw);
            let store = PackStore::from_parts(
                &mk(
                    "pack_0000.tvj",
                    4,
                    crc,
                    4,
                    JsonSig512::from_words([u64::MAX; 8]),
                )
                .encode(),
                std::vec![pb],
            )
            .unwrap();
            assert!(
                store
                    .query(None, None, |s, _, _| Some(String::from(s)))
                    .unwrap()
                    .0
                    .is_empty()
            );
        }
        #[test]
        fn scan_ndjson_tape_and_lazy_match_and_propagate_errors() {
            assert!(scan_ndjson_tape("", |_| Some(1usize)).unwrap().is_empty());
            assert!(
                scan_ndjson_lazy("", |_| Ok(Some(1usize)))
                    .unwrap()
                    .is_empty()
            );

            let mut nd = String::new();
            for i in 0..45_000u64 {
                let status = if i % 11 == 0 { "err" } else { "ok" };
                nd.push_str(&std::format!(
                    "{{\"id\":{i},\"status\":\"{status}\",\"msg\":\"payload-{i:05}-padding-for-multi-unit-split\"}}\n"
                ));
            }
            assert!(nd.len() > 2_500_000);
            let exp: Vec<u64> = (0..45_000u64).filter(|i| i % 11 == 0).collect();

            let tp = scan_ndjson_tape(&nd, |tp| {
                let r = tp.root();
                (r.get("status").and_then(|v| v.as_str()) == Some("err"))
                    .then(|| r.get("id").and_then(|v| v.as_u64()))
                    .flatten()
            })
            .unwrap();
            let ch = crate::KeyChoker::new(&["id", "status"]);
            let lz = scan_ndjson_lazy(&nd, |doc| {
                let (mut id, mut ok) = (None, false);
                doc.object_entries_choked(&ch, |slot, _, v| {
                    match slot {
                        0 => id = v.as_u64()?,
                        1 => ok = v.as_str()?.as_deref() == Some("err"),
                        _ => {}
                    }
                    Ok(true)
                })?;
                Ok(ok.then_some(id).flatten())
            })
            .unwrap();
            assert_eq!(tp, exp);
            assert_eq!(lz, exp);

            let bad = std::format!("{nd}{{\"id\":");
            assert!(scan_ndjson_tape(&bad, |_| Some(1u64)).is_err());
            assert!(scan_ndjson_lazy(&bad, |_| Ok(Some(1u64))).is_err());

            let tp_par = scan_ndjson_tape_par(&nd, |tp| {
                let r = tp.root();
                (r.get("status").and_then(|v| v.as_str()) == Some("err"))
                    .then(|| r.get("id").and_then(|v| v.as_u64()))
                    .flatten()
            })
            .unwrap();
            let lz_par = scan_ndjson_lazy_par(&nd, |doc| {
                let (mut id, mut ok) = (None, false);
                doc.object_entries_choked(&ch, |slot, _, v| {
                    match slot {
                        0 => id = v.as_u64()?,
                        1 => ok = v.as_str()?.as_deref() == Some("err"),
                        _ => {}
                    }
                    Ok(true)
                })?;
                Ok(ok.then_some(id).flatten())
            })
            .unwrap();
            assert_eq!(tp_par, exp);
            assert_eq!(lz_par, exp);
        }
        #[test]
        fn pack_store_disk_mmap_crc_conj_and_v1_compat() {
            let mut nd = String::new();
            let mut exp_conj = Vec::new();
            for i in 0..600u64 {
                let st = if i % 10 == 0 { "error" } else { "ok" };
                let reg = if i % 15 == 0 {
                    "eu-west-1"
                } else {
                    "us-east-1"
                };
                if st == "error" && reg == "eu-west-1" {
                    exp_conj.push(i);
                }
                let _ = writeln!(
                    nd,
                    "{{\"id\":{i},\"status\":\"{st}\",\"region\":\"{reg}\"}}"
                );
            }
            let dir = std::env::temp_dir().join(std::format!(
                "tanuki_tesla_test_{}_{:?}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_nanos()
            ));
            let mut pb = PackBuilder::create(&dir).unwrap();
            pb.set_target_pack_size(8192);
            pb.add_ndjson(nd.as_bytes());
            let disk_created = pb.finish_dir().unwrap();
            assert!(disk_created.packs_in_memory().is_none());

            let opened = PackStore::open(&dir).unwrap().with_verify_crc(true);
            let q_conj =
                build_query512_any(&[r#""status":"error""#, r#""region":"eu-west-1""#]).unwrap();
            let pf_conj = AndMask::from_masks(std::vec![
                JsonMask::literal(br#""status":"error""#).unwrap(),
                JsonMask::literal(br#""region":"eu-west-1""#).unwrap(),
            ])
            .unwrap();
            let (got_open, _) = opened
                .query_conj(&q_conj, None, |line, _, _| {
                    pf_conj
                        .matches_line(line.as_bytes())
                        .then(|| extract_u64_after_key(line.as_bytes(), br#""id":"#))
                        .flatten()
                })
                .unwrap();
            assert_eq!(got_open, exp_conj);

            #[cfg(any(unix, windows))]
            {
                let mm = unsafe { PackStore::open_mmap(&dir).unwrap() }.with_verify_crc(true);
                let (got_mm, _) = mm
                    .query_conj(&q_conj, None, |line, _, _| {
                        pf_conj
                            .matches_line(line.as_bytes())
                            .then(|| extract_u64_after_key(line.as_bytes(), br#""id":"#))
                            .flatten()
                    })
                    .unwrap();
                assert_eq!(got_mm, exp_conj);
            }

            let m = opened.manifest();
            let mut v1 = Vec::from(*pack::MANIFEST_MAGIC_V1);
            v1.extend_from_slice(&pack::FORMAT_VERSION.to_le_bytes());
            v1.extend_from_slice(&(m.packs.len() as u32).to_le_bytes());
            v1.extend_from_slice(&(m.docs_meta.len() as u64).to_le_bytes());
            for p in &m.packs {
                v1.extend_from_slice(&p.pack_id.to_le_bytes());
                v1.extend_from_slice(&p.doc_count.to_le_bytes());
                v1.extend_from_slice(&p.content_len.to_le_bytes());
                v1.extend_from_slice(&p.content_crc32.to_le_bytes());
                let nb = p.filename.as_bytes();
                v1.extend_from_slice(&(nb.len() as u16).to_le_bytes());
                v1.extend_from_slice(nb);
            }
            for (d, sig) in m.docs_meta.iter().zip(&m.ngrams) {
                v1.extend_from_slice(&d.doc_id.to_le_bytes());
                v1.extend_from_slice(&d.pack_id.to_le_bytes());
                v1.extend_from_slice(&d.offset.to_le_bytes());
                v1.extend_from_slice(&d.length.to_le_bytes());
                v1.push(d.flags() as u8);
                sig.into_words()
                    .iter()
                    .for_each(|w| v1.extend_from_slice(&w.to_le_bytes()));
            }
            let decoded_v1 = Manifest::decode(&v1).unwrap();
            assert_eq!(decoded_v1.packs, m.packs);
            assert_eq!(decoded_v1.docs_meta, m.docs_meta);
            assert_eq!(decoded_v1.ngrams, m.ngrams);

            assert!(Manifest::decode(b"bad_man").is_err());
            let m_raw = m.encode();
            assert!(Manifest::decode(&m_raw[..m_raw.len() - 1]).is_err());
            let mut m_bad_magic = m_raw.clone();
            m_bad_magic[0] = b'X';
            assert!(Manifest::decode(&m_bad_magic).is_err());
            let pack_path = dir.join(&m.packs[0].filename);
            let mut pack_bytes = std::fs::read(&pack_path).unwrap();
            let mid = pack_bytes.len() / 2;
            pack_bytes[mid] ^= 0xFF;
            std::fs::write(&pack_path, &pack_bytes).unwrap();
            assert!(PackStore::open(&dir).is_err());

            let _ = std::fs::remove_dir_all(&dir);
        }

        #[test]
        fn pack_query_quorum_and_fuzzy_zero_false_negatives() {
            let mut nd = String::new();
            let mut exp_quorum = Vec::new();
            let mut exp_fuzzy = Vec::new();
            for i in 0..320u64 {
                let p0 = i % 5 == 0;
                let p1 = i % 7 == 0;
                let p2 = i % 11 == 0;
                let p3 = i % 13 == 0;
                let p4 = i % 17 == 0;
                let hits = usize::from(p0)
                    + usize::from(p1)
                    + usize::from(p2)
                    + usize::from(p3)
                    + usize::from(p4);
                if hits >= 3 {
                    exp_quorum.push(i);
                }
                let svc = if i == 137 {
                    exp_fuzzy.push(i);
                    "paymXnts-gateway-prod"
                } else if i == 251 {
                    exp_fuzzy.push(i);
                    "payments-gateway-prod"
                } else {
                    "frontend-router-edge"
                };
                let _ = writeln!(
                    nd,
                    "{{\"id\":{i},\"a\":\"{}\",\"b\":\"{}\",\"c\":\"{}\",\"d\":\"{}\",\"e\":\"{}\",\"svc\":\"{svc}\"}}",
                    if p0 { "alpha_hit" } else { "none" },
                    if p1 { "bravo_hit" } else { "none" },
                    if p2 { "charlie_hit" } else { "none" },
                    if p3 { "delta_hit" } else { "none" },
                    if p4 { "echo_hit" } else { "none" },
                );
            }
            let store = bpack(nd.as_bytes(), "perdoc", 0, is_err);
            let qs = build_query512_any(&[
                "alpha_hit",
                "bravo_hit",
                "charlie_hit",
                "delta_hit",
                "echo_hit",
            ])
            .unwrap();
            let (got_q, st_q) = store
                .query_quorum(&qs, 3, None, |line, _, _| {
                    let needles = [
                        "alpha_hit",
                        "bravo_hit",
                        "charlie_hit",
                        "delta_hit",
                        "echo_hit",
                    ];
                    let cnt = needles.iter().filter(|&&n| line.contains(n)).count();
                    (cnt >= 3)
                        .then(|| extract_u64_after_key(line.as_bytes(), br#""id":"#))
                        .flatten()
                })
                .unwrap();
            assert_eq!(got_q, exp_quorum);
            assert!(st_q.pruned_docs > 250);

            // 1-char substitution affects at most 4 4-grams -> at most 8 signature bit positions.
            let q_svc = build_query512("payments-gateway-prod").unwrap();
            let (got_f, st_f) = store
                .query_fuzzy(&q_svc, 8, None, |line, _, _| {
                    (line.contains("payments-gateway-prod")
                        || line.contains("paymXnts-gateway-prod"))
                    .then(|| extract_u64_after_key(line.as_bytes(), br#""id":"#))
                    .flatten()
                })
                .unwrap();
            assert_eq!(got_f, exp_fuzzy);
            assert!(st_f.pruned_docs > 280);
        }
    }
}
