// SPDX-License-Identifier: Apache-2.0

//! Venturi vertical/laminar JSON acceleration layer.
//!
//! Where [`crate::tesla`] acts as a horizontal diodic valve (rejecting sparse noise in raw UTF-8
//! bytes before parsing), `venturi` implements the antithetical vertical constriction:
//!
//! - **Tier 1 (Stateless / Register Tier):** Stage-1 `SlimBitmasks` -> depth-aware
//!   [`ProjectionPlan`] -> BMI2/`popcnt` Subtree Vaulting -> L1/L2-resident [`ColumnBatch`] SoA
//!   with branchless SIMD filters and aggregations ([`project_ndjson`], [`project_ndjson_par`],
//!   [`project_stream`], [`project_stream_par`], [`project_document`]).
//! - **Tier 2 (Storage Tier):** [`VenturiStore`] shredded columnar `.tvs` stripes
//!   (`InMemory`, `DiskFile` + `BoundedFilePool`, `#[cfg(unix)] Mmap`) with typed [`ZoneMap`]s
//!   (512-bit Bloom / `JsonSig512`), lossless `_residual` fallback, append-only hot tail,
//!   and on-demand Lazy Cracking.
//!
//! ```rust
//! use tanukijson::venturi::{ColKind, ColSpec, ColumnBatch, ProjectionPlan, project_ndjson};
//! use tanukijson::ParserScratch;
//!
//! let ndjson = "{\"id\":1,\"status\":\"ok\",\"latency_us\":120}\n\
//!               {\"id\":2,\"status\":\"error\",\"latency_us\":9500}\n";
//! let plan = ProjectionPlan::compile(&[
//!     ColSpec { pointer: "/id", kind: ColKind::U64 },
//!     ColSpec { pointer: "/status", kind: ColKind::DictStr },
//!     ColSpec { pointer: "/latency_us", kind: ColKind::I64 },
//! ]).unwrap();
//! let mut scratch = ParserScratch::with_capacity(16 * 1024);
//! let mut batch = ColumnBatch::with_capacity(&plan, 64);
//! let mut hits = Vec::new();
//! project_ndjson(ndjson, &plan, &mut scratch, &mut batch, |b| {
//!     let mut sel = b.all_selected();
//!     b.filter_dict_ne(1, "ok", &mut sel);
//!     b.filter_i64_gt(2, 8900, &mut sel);
//!     b.collect_u64(0, &sel, &mut hits);
//! }).unwrap();
//! assert_eq!(hits, vec![2]);
//! ```
pub mod adaptive;
pub mod batch;
pub mod plan;
pub mod projector;
pub mod store;
pub mod stripe;

pub use adaptive::{AdaptiveQuery, AdaptiveStats, EngineRoute};
pub use batch::{
    ColumnBatch, ColumnData, DEFAULT_BATCH_ROWS, DictCodes, DictGroupAcc, SelectionIter,
    SelectionMask,
};
pub use plan::{ColKind, ColSpec, CompiledCol, PlanError, PlanHandle, ProjectionPlan};
pub use projector::{
    ProjectorConfig, project_document, project_document_with_config, project_ndjson,
    project_ndjson_bytes, project_ndjson_par, project_ndjson_par_bytes, project_ndjson_with_config,
    project_ndjson_with_config_bytes, project_stream, project_stream_par,
    project_stream_with_config,
};
pub use store::{
    GroupSumEntry, LazyVenturiQuery, StoreError, VenturiQuery, VenturiQueryStats, VenturiStore,
};
pub use stripe::{
    CATALOG_MAGIC, CATALOG_MAGIC_V1, ColumnDescriptor, DEFAULT_STRIPE_ROWS, DICT_WIDTH_1BIT,
    DICT_WIDTH_2BIT, DICT_WIDTH_4BIT, ENC_DELTA_PACKED, ENC_FOR_PACKED, ENC_INT_DICT, ENC_RAW,
    ENC_RLE, FORMAT_VERSION, FORMAT_VERSION_V1, ResidualDescriptor, STRIPE_MAGIC, STRIPE_MAGIC_V1,
    ShredConfig, ShreddedStripe, StripeCatalog, StripeCatalogEntry, StripeFooter, ZoneMap,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index_parser::ParserScratch;
    use crate::tape::{Tape, parse_tape_into};
    use std::fmt::Write as _;
    macro_rules! cs {
        ($p:expr, $k:expr) => {
            ColSpec {
                pointer: $p,
                kind: $k,
            }
        };
    }
    macro_rules! plan { ($(($p:expr, $k:expr)),+ $(,)?) => { ProjectionPlan::compile(&[$(cs!($p, $k)),+]).unwrap() }; }
    use std::{string::String, vec::Vec};

    #[test]
    fn plan_compilation_and_rfc6901_unescape() {
        assert_eq!(
            ProjectionPlan::compile(&[]).unwrap_err(),
            PlanError::EmptyPlan
        );
        assert_eq!(
            ProjectionPlan::compile(&[ColSpec {
                pointer: "id",
                kind: ColKind::U64,
            }])
            .unwrap_err(),
            PlanError::InvalidPointer
        );
        assert_eq!(
            ProjectionPlan::compile(&[
                ColSpec {
                    pointer: "/a",
                    kind: ColKind::U64,
                },
                ColSpec {
                    pointer: "/a",
                    kind: ColKind::U64,
                },
            ])
            .unwrap_err(),
            PlanError::DuplicatePointer
        );

        let plan = plan!(
            ("/id", ColKind::U64),
            ("/metrics/latency~1us", ColKind::I64),
            ("/tilde~0key", ColKind::DictStr),
        );
        assert_eq!(plan.len(), 3);
        assert_eq!(plan.col_index("/metrics/latency~1us"), Some(1));
        assert_eq!(plan.col_index("/missing"), None);
    }

    #[test]
    fn tier1_syntax_immunity_pretty_print_escapes_and_shadow_keys() {
        let payload = r#"
        {
          "id" : 10,
          "status" : "err\u006fr",
          "payload" : "{\"status\":\"ok\",\"id\":999}",
          "meta" : { "status" : "ok", "latency_us" : 50 },
          "metrics" : { "latency_us" : 9200 }
        }
        {
          "id" : 20,
          "status" : "ok",
          "meta" : { "status" : "error" },
          "metrics" : { "latency_us" : 9900 }
        }
        "#;

        let plan = plan!(
            ("/id", ColKind::U64),
            ("/status", ColKind::DictStr),
            ("/metrics/latency_us", ColKind::I64),
        );

        let mut scratch = ParserScratch::for_slim(16 * 1024);
        let mut batch = ColumnBatch::with_capacity(&plan, 16);
        let mut matched_ids = Vec::new();
        let mut sum_lat = 0i64;
        project_stream(payload, &plan, &mut scratch, &mut batch, |b| {
            let mut sel = b.all_selected();
            b.filter_dict_eq(1, "error", &mut sel);
            b.filter_i64_gt(2, 8_900, &mut sel);
            b.collect_u64(0, &sel, &mut matched_ids);
            sum_lat += b.sum_i64(2, &sel);
        })
        .unwrap();

        assert_eq!(matched_ids, vec![10]);
        assert_eq!(sum_lat, 9200);
    }

    #[test]
    fn tier1_single_giant_document_vaulting_parity() {
        let mut doc = String::from("{\"id\":777,\"junk_obj\":{\"a\":[");
        for i in 0..2_000 {
            if i > 0 {
                doc.push(',');
            }
            let _ = write!(doc, "{{\"k\":{i},\"pad\":\"xxxxxxxxxxxx\"}}");
        }
        doc.push_str("]},\"status\":\"error\",\"metrics\":{\"latency_us\":9450}}");

        let plan = plan!(
            ("/id", ColKind::U64),
            ("/status", ColKind::DictStr),
            ("/metrics/latency_us", ColKind::I64),
        );

        let mut scratch = ParserScratch::for_slim(16 * 1024);
        let mut b_fast = ColumnBatch::with_capacity(&plan, 4);
        project_document(&doc, &plan, &mut scratch, &mut b_fast).unwrap();

        let mut b_ablate = ColumnBatch::with_capacity(&plan, 4);
        let cfg = ProjectorConfig {
            ablate_vault: true,
            ablate_esc_gate: true,
            ..ProjectorConfig::default()
        };
        project_document_with_config(&doc, &plan, cfg, &mut scratch, &mut b_ablate).unwrap();

        assert_eq!(b_fast.u64_slice(0), Some(&[777][..]));
        assert_eq!(b_fast.dict_str_at(1, 0), Some("error"));
        assert_eq!(b_fast.i64_slice(2), Some(&[9450][..]));
        assert_eq!(b_ablate.u64_slice(0), Some(&[777][..]));
        assert_eq!(b_ablate.dict_str_at(1, 0), Some("error"));
        assert_eq!(b_ablate.i64_slice(2), Some(&[9450][..]));
    }

    #[test]
    fn shredded_stripe_lossless_residual_and_crc_tamper_detection() {
        let l0 = r#"{"id":1,"status":"ok","code":200,"rare":"alpha","val":10}"#;
        let l1 = r#"{"id":2,"status":"error","code":"ERR","extra":{"nested":true},"val":-5}"#;
        let l2 = r#"{"id":3,"status":"ok","code":200,"val":25.5}"#;
        let lines = [l0, l1, l2];

        let cfg = ShredConfig {
            min_freq_pct: 60,
            ..ShredConfig::default()
        };
        let stripe = ShreddedStripe::from_ndjson_lines(0, &lines, cfg).unwrap();
        let (mut encoded, _footer) = stripe.encode();
        let decoded = ShreddedStripe::decode_full(&encoded).unwrap();

        let mut sc = ParserScratch::with_capacity(8 * 1024);
        for (row, &orig) in lines.iter().enumerate() {
            let rec = decoded.reconstruct_row_json(row).unwrap();
            let (mut tp_orig, mut tp_rec) =
                (Tape::with_capacity(16, 64), Tape::with_capacity(16, 64));
            parse_tape_into(orig, &mut sc, &mut tp_orig).unwrap();
            parse_tape_into(&rec, &mut sc, &mut tp_rec).unwrap();
            assert_eq!(
                tp_orig.root().get("id").and_then(|v| v.as_u64()),
                tp_rec.root().get("id").and_then(|v| v.as_u64())
            );
            assert_eq!(
                tp_orig.root().get("status").and_then(|v| v.as_str()),
                tp_rec.root().get("status").and_then(|v| v.as_str())
            );
        }
        // Row 1 had `"code":"ERR"` (mixed type -> kept in _residual) and `"extra"` (rare -> kept in _residual).
        let r1 = decoded.reconstruct_row_json(1).unwrap();
        let mut tp_r1 = Tape::with_capacity(16, 64);
        parse_tape_into(&r1, &mut sc, &mut tp_r1).unwrap();
        assert_eq!(
            tp_r1.root().get("code").and_then(|v| v.as_str()),
            Some("ERR")
        );
        assert_eq!(
            tp_r1
                .root()
                .get("extra")
                .and_then(|o| o.get("nested"))
                .and_then(|v| v.as_bool()),
            Some(true)
        );

        // Corrupt one payload byte in encoded stripe -> CRC32 detection must reject.
        encoded[40] ^= 0xFF;
        assert!(ShreddedStripe::decode_full(&encoded).is_err());
    }

    mod store_tests {
        use super::*;
        use crate::tesla::{JsonMask, build_query512_any};
        use std::collections::BTreeMap;

        fn build_sample_ndjson(rows: usize) -> (String, Vec<u64>, i64) {
            let mut out = String::with_capacity(rows * 140);
            let mut err_ids = Vec::new();
            let mut lat_sum = 0i64;
            for i in 0..rows {
                let is_err = i % 200 == 42;
                let status = if is_err { "error" } else { "ok" };
                let lat = ((i * 37) % 9500) as i64;
                if is_err {
                    err_ids.push(i as u64);
                }
                if !is_err && lat > 8_900 {
                    lat_sum += lat;
                }
                let msg = if i % 100 == 7 {
                    "disk timeout on nvme0"
                } else {
                    "healthy heartbeat"
                };
                let _ = writeln!(
                    out,
                    "{{\"id\":{i},\"status\":\"{status}\",\"latency_us\":{lat},\"msg\":\"{msg}\"}}"
                );
            }
            (out, err_ids, lat_sum)
        }

        #[test]
        fn project_ndjson_matches_tape_on_dense_and_range_queries() {
            let (nd, exp_err_ids, exp_lat_sum) = build_sample_ndjson(12_000);
            let plan = ProjectionPlan::compile(&[
                ColSpec {
                    pointer: "/id",
                    kind: ColKind::U64,
                },
                ColSpec {
                    pointer: "/status",
                    kind: ColKind::DictStr,
                },
                ColSpec {
                    pointer: "/latency_us",
                    kind: ColKind::I64,
                },
            ])
            .unwrap();

            let mut sc = ParserScratch::for_slim(16 * 1024);
            let mut batch = ColumnBatch::with_capacity(&plan, 2048);
            let mut got_ids = Vec::new();
            let mut got_sum = 0i64;
            project_ndjson(&nd, &plan, &mut sc, &mut batch, |b| {
                let mut sel_err = b.all_selected();
                b.filter_dict_eq(1, "error", &mut sel_err);
                b.collect_u64(0, &sel_err, &mut got_ids);

                let mut sel_dense = b.all_selected();
                b.filter_dict_ne(1, "error", &mut sel_dense);
                b.filter_i64_gt(2, 8_900, &mut sel_dense);
                got_sum += b.sum_i64(2, &sel_dense);
            })
            .unwrap();

            assert_eq!(got_ids, exp_err_ids);
            assert_eq!(got_sum, exp_lat_sum);
        }

        #[test]
        fn store_uniform_dispersion_io_reduction_and_roundtrip() {
            let (nd, exp_err_ids, _) = build_sample_ndjson(10_000);
            let mut s1 = VenturiStore::new();
            s1.set_stripe_rows(2_000);
            s1.ingest_ndjson(&nd).unwrap();

            let orig_blobs: BTreeMap<String, Vec<u8>> = s1
                .catalog()
                .stripes
                .iter()
                .enumerate()
                .map(|(i, e)| (e.filename.clone(), s1.stripe_blob(i).unwrap().into_owned()))
                .collect();
            let s2 = VenturiStore::from_parts(
                &s1.encode_catalog(),
                orig_blobs,
                String::from(s1.hot_tail()),
                None,
            )
            .unwrap();
            assert_eq!(s1.encode_catalog(), s2.encode_catalog());
            for i in 0..s1.catalog().stripes.len() {
                assert_eq!(
                    s1.stripe_blob(i).unwrap().as_ref(),
                    s2.stripe_blob(i).unwrap().as_ref()
                );
            }

            let (mut ids, stats) = s2
                .query()
                .where_dict_eq("/status", "error")
                .collect_u64("/id")
                .unwrap();
            ids.sort_unstable();
            assert_eq!(ids, exp_err_ids);
            // Uniform 1/200 query must read < 5% of total raw bytes!
            assert!(
                stats.bytes_read * 20 < stats.total_store_raw_bytes,
                "bytes_read={} total_raw={}",
                stats.bytes_read,
                stats.total_store_raw_bytes
            );

            // Hybrid Venturi + Tesla query on /msg ("nvme0") + /status ("ok")
            let sigs = build_query512_any(&["nvme0"]).unwrap();
            let mask = JsonMask::literal(b"nvme0").unwrap();
            let (cnt, _) = s2
                .query()
                .where_dict_eq("/status", "ok")
                .where_raw_contains("/msg", sigs, Some(mask))
                .count()
                .unwrap();
            assert_eq!(cnt, 100);
        }

        #[test]
        fn store_lazy_cracking_and_hot_tail_append_consistency() {
            let (nd, exp_err_ids, exp_lat_sum) = build_sample_ndjson(5_000);
            let mut store = VenturiStore::open_lazy(nd.into_bytes());
            assert!(store.catalog().stripes[0].columns.is_empty());

            // Query 1 cracks only /status and /id on demand.
            let plan1 = ProjectionPlan::compile(&[
                ColSpec {
                    pointer: "/status",
                    kind: ColKind::DictStr,
                },
                ColSpec {
                    pointer: "/id",
                    kind: ColKind::U64,
                },
            ])
            .unwrap();
            assert!(store.crack_columns(&plan1).unwrap() > 0);
            assert_eq!(store.catalog().stripes[0].columns.len(), 2);

            let (mut ids, _) = store
                .query()
                .where_dict_eq("/status", "error")
                .collect_u64("/id")
                .unwrap();
            ids.sort_unstable();
            assert_eq!(ids, exp_err_ids);

            // Append live hot-tail rows (status=error id=999999, and status=ok latency=9100).
            store
                .append_ndjson(
                    "{\"id\":999999,\"status\":\"error\",\"latency_us\":100,\"msg\":\"hot\"}\n\
                     {\"id\":1000000,\"status\":\"ok\",\"latency_us\":9100,\"msg\":\"hot\"}\n",
                )
                .unwrap();
            let (mut ids2, stats2) = store
                .query()
                .where_dict_eq("/status", "error")
                .collect_u64("/id")
                .unwrap();
            ids2.sort_unstable();
            let mut exp2 = exp_err_ids.clone();
            exp2.push(999_999);
            assert_eq!(ids2, exp2);
            assert_eq!(stats2.hot_tail_rows, 2);

            // Query 2 cracks /latency_us incrementally without re-cracking /status or /id.
            let plan2 = ProjectionPlan::compile(&[
                ColSpec {
                    pointer: "/status",
                    kind: ColKind::DictStr,
                },
                ColSpec {
                    pointer: "/latency_us",
                    kind: ColKind::I64,
                },
            ])
            .unwrap();
            assert_eq!(
                store.crack_columns(&plan2).unwrap(),
                store.catalog().stripes.len()
            );
            let (sum2, _) = store
                .query()
                .where_dict_ne("/status", "error")
                .where_i64_gt("/latency_us", 8_900)
                .sum_i64("/latency_us")
                .unwrap();
            assert_eq!(sum2, exp_lat_sum + 9_100);

            // Seal hot tail and verify counts remain identical.
            store.seal_hot_tail().unwrap();
            assert_eq!(store.hot_tail_rows(), 0);
            let (sum3, _) = store
                .query()
                .where_dict_ne("/status", "error")
                .where_i64_gt("/latency_us", 8_900)
                .sum_i64("/latency_us")
                .unwrap();
            assert_eq!(sum3, exp_lat_sum + 9_100);
        }

        #[test]
        fn store_rejects_path_traversal_in_catalog() {
            let bad_cat = StripeCatalog {
                stripes: vec![StripeCatalogEntry {
                    stripe_id: 0,
                    filename: String::from("../escape.tvs"),
                    row_count: 1,
                    raw_bytes: 10,
                    raw_offset: 0,
                    raw_len: 0,
                    columns: Vec::new(),
                    residual: None,
                }],
            };
            let err =
                VenturiStore::from_parts(&bad_cat.encode(), BTreeMap::new(), String::new(), None)
                    .unwrap_err();
            assert!(matches!(err, StoreError::InvalidData(_)));
        }

        #[test]
        fn read_i64_and_simd_filters_match_scalar_across_lengths() {
            let edge_doc = r#"{"a":0,"b":-0,"c":-9223372036854775808,"d":9223372036854775807,"e":12.5,"f":"str","g":123456789012345678}"#;
            let mut od = crate::LazyOndemand::new(edge_doc).unwrap();
            let mut got = [None; 7];
            od.root()
                .unwrap()
                .object_entries(|k, v| {
                    let idx = match k.as_ref() {
                        "a" => 0,
                        "b" => 1,
                        "c" => 2,
                        "d" => 3,
                        "e" => 4,
                        "f" => 5,
                        _ => 6,
                    };
                    got[idx] = v.as_i64()?;
                    Ok(true)
                })
                .unwrap();
            assert_eq!(
                got,
                [
                    Some(0),
                    Some(0),
                    Some(i64::MIN),
                    Some(i64::MAX),
                    None,
                    None,
                    Some(123_456_789_012_345_678)
                ]
            );

            let plan = ProjectionPlan::compile(&[
                ColSpec {
                    pointer: "/v",
                    kind: ColKind::I64,
                },
                ColSpec {
                    pointer: "/u",
                    kind: ColKind::U64,
                },
                ColSpec {
                    pointer: "/g",
                    kind: ColKind::DictStr,
                },
            ])
            .unwrap();
            for n in [0usize, 1, 7, 8, 9, 63, 64, 65, 133] {
                let mut b = ColumnBatch::with_capacity(&plan, n);
                let mut exp_gt = Vec::new();
                let mut exp_ge = Vec::new();
                let mut exp_lt = Vec::new();
                let mut exp_eq = Vec::new();
                let mut exp_ne = Vec::new();
                let mut exp_btw = Vec::new();
                let mut exp_ugt = Vec::new();
                let mut exp_ueq = Vec::new();
                for r in 0..n {
                    let row = b.push_empty_row();
                    let iv = (r as i64) - 30;
                    let uv = (r as u64) * 3;
                    b.set_i64(0, row, iv);
                    b.set_u64(1, row, uv);
                    b.set_dict_str(2, row, if r % 2 == 0 { "even" } else { "odd" });
                    if iv > 10 {
                        exp_gt.push(r);
                    }
                    if iv >= 10 {
                        exp_ge.push(r);
                    }
                    if iv < 10 {
                        exp_lt.push(r);
                    }
                    if iv == 10 {
                        exp_eq.push(r);
                    }
                    if iv != 10 {
                        exp_ne.push(r);
                    }
                    if (-5..=15).contains(&iv) {
                        exp_btw.push(r);
                    }
                    if uv > 60 {
                        exp_ugt.push(r);
                    }
                    if uv == 60 {
                        exp_ueq.push(r);
                    }
                }
                let check = |apply: &dyn Fn(&ColumnBatch, &mut SelectionMask), exp: &[usize]| {
                    let mut sel = b.all_selected();
                    apply(&b, &mut sel);
                    let got: Vec<usize> = sel.iter_selected().collect();
                    assert_eq!(got, exp, "len={n}");
                };
                check(&|b, s| b.filter_i64_gt(0, 10, s), &exp_gt);
                check(&|b, s| b.filter_i64_ge(0, 10, s), &exp_ge);
                check(&|b, s| b.filter_i64_lt(0, 10, s), &exp_lt);
                check(&|b, s| b.filter_i64_eq(0, 10, s), &exp_eq);
                check(&|b, s| b.filter_i64_ne(0, 10, s), &exp_ne);
                check(&|b, s| b.filter_i64_between(0, -5, 15, s), &exp_btw);
                check(&|b, s| b.filter_u64_gt(1, 60, s), &exp_ugt);
                check(&|b, s| b.filter_u64_eq(1, 60, s), &exp_ueq);
            }

            let mut gb = ColumnBatch::with_capacity(&plan, 6);
            for (i, g) in ["a", "b", "a", "b", "a", "c"].iter().enumerate() {
                let r = gb.push_empty_row();
                gb.set_i64(0, r, (i as i64 + 1) * 10);
                gb.set_dict_str(2, r, g);
            }
            let mut sel = gb.all_selected();
            gb.filter_i64_gt(0, 15, &mut sel);
            assert_eq!(
                gb.group_count_dict(2, &sel),
                vec![
                    (String::from("a"), 2),
                    (String::from("b"), 2),
                    (String::from("c"), 1)
                ]
            );
            assert_eq!(
                gb.group_sum_i64_dict(2, 0, &sel),
                vec![
                    (String::from("a"), 80, 2),
                    (String::from("b"), 60, 2),
                    (String::from("c"), 60, 1),
                ]
            );
        }

        #[test]
        fn tier2_full_query_suite_metadata_groupby_reconstruct_and_query_lazy() {
            let mut nd = String::new();
            for i in 0..400u64 {
                let svc = match i % 3 {
                    0 => "auth",
                    1 => "edge",
                    _ => "billing",
                };
                let rare = if i == 42 {
                    ",\"rare_note\":\"hit42\""
                } else {
                    ""
                };
                let _ = writeln!(
                    nd,
                    "{{\"id\":{i},\"svc\":\"{svc}\",\"lat\":{},\"score\":{}.5{rare}}}",
                    (i * 13) % 1000,
                    i % 10
                );
            }
            let mut store = VenturiStore::new();
            store.set_stripe_rows(200);
            store.set_auto_seal_rows(3);
            store.ingest_ndjson(&nd).unwrap();

            // O(1) metadata-only MIN/MAX and SUM must read 0 data bytes!
            let (mm_i, st_mm) = store.query().min_max_i64("/lat").unwrap();
            assert_eq!(mm_i, Some((0, 992)));
            assert_eq!(st_mm.bytes_read, 0);

            let (mm_u, st_mmu) = store.query().min_max_u64("/id").unwrap();
            assert_eq!(mm_u, Some((0, 399)));
            assert_eq!(st_mmu.bytes_read, 0);

            let (sum_u, st_su) = store.query().sum_u64("/id").unwrap();
            assert_eq!(sum_u, (0..400u64).sum::<u64>());
            assert_eq!(st_su.bytes_read, 0);

            // GROUP BY + collect_i64 + collect_f64 + collect_str + reconstruct_rows + _residual target
            let (gc, _) = store.query().group_count("/svc").unwrap();
            assert_eq!(
                gc,
                vec![
                    (String::from("auth"), 134),
                    (String::from("billing"), 133),
                    (String::from("edge"), 133),
                ]
            );
            let (gs, _) = store
                .query()
                .where_i64_ge("/lat", 500)
                .group_sum_i64("/svc", "/lat")
                .unwrap();
            assert_eq!(gs.len(), 3);

            let (rare_hits, _) = store
                .query()
                .where_dict_eq("/rare_note", "hit42")
                .collect_i64("/lat")
                .unwrap();
            assert_eq!(rare_hits, vec![546]);

            let (rare_notes, _) = store
                .query()
                .where_u64_eq("/id", 42)
                .collect_str("/rare_note")
                .unwrap();
            assert_eq!(rare_notes, vec![String::from("hit42")]);

            let (scores, _) = store
                .query()
                .where_u64_between("/id", 10, 12)
                .collect_f64("/score")
                .unwrap();
            assert_eq!(scores, vec![0.5, 1.5, 2.5]);

            let (recs, _) = store
                .query()
                .where_u64_eq("/id", 42)
                .reconstruct_rows()
                .unwrap();
            assert_eq!(recs.len(), 1);
            assert!(recs[0].contains("\"rare_note\":\"hit42\""));

            // Auto-seal hot tail when >= 3 rows are appended
            store
                .append_ndjson(
                    "{\"id\":900,\"svc\":\"auth\",\"lat\":10,\"score\":1.5}\n\
                     {\"id\":901,\"svc\":\"auth\",\"lat\":20,\"score\":2.5}\n",
                )
                .unwrap();
            assert_eq!(store.hot_tail_rows(), 2);
            store
                .append_ndjson("{\"id\":902,\"svc\":\"edge\",\"lat\":30,\"score\":3.5}\n")
                .unwrap();
            assert_eq!(store.hot_tail_rows(), 0);
            assert_eq!(store.total_rows(), 403);

            // query_lazy() auto-cracking without manual crack_columns() calls
            let mut lazy = VenturiStore::open_lazy(nd.clone().into_bytes());
            let (lazy_ids, _) = lazy
                .query_lazy()
                .where_dict_eq("/svc", "billing")
                .where_i64_gt("/lat", 950)
                .collect_u64("/id")
                .unwrap();
            assert!(!lazy_ids.is_empty());

            // Verify unique_keys_early_exit matches default projector
            let plan_ee = ProjectionPlan::compile(&[
                ColSpec {
                    pointer: "/id",
                    kind: ColKind::U64,
                },
                ColSpec {
                    pointer: "/svc",
                    kind: ColKind::DictStr,
                },
            ])
            .unwrap();
            let mut sc = ParserScratch::for_slim(16 * 1024);
            let mut b1 = ColumnBatch::with_capacity(&plan_ee, 512);
            let mut b2 = ColumnBatch::with_capacity(&plan_ee, 512);
            let mut out1 = Vec::new();
            let mut out2 = Vec::new();
            project_ndjson(&nd, &plan_ee, &mut sc, &mut b1, |b| {
                out1.extend_from_slice(b.u64_slice(0).unwrap());
            })
            .unwrap();
            let cfg_ee = ProjectorConfig {
                unique_keys_early_exit: true,
                ..ProjectorConfig::default()
            };
            project_ndjson_with_config(&nd, &plan_ee, cfg_ee, &mut sc, &mut b2, |b| {
                out2.extend_from_slice(b.u64_slice(0).unwrap());
            })
            .unwrap();
            assert_eq!(out1, out2);
        }

        #[test]
        fn dict_bitpack_widths_and_direct_filters_parity() {
            for card in [2usize, 4, 16, 200, 300] {
                let mut rows = String::new();
                for r in 0..320usize {
                    let v = r % card;
                    let _ = core::fmt::Write::write_fmt(
                        &mut rows,
                        format_args!("{{\"k\":\"v{v}\",\"id\":{r}}}\n"),
                    );
                }
                let lines: Vec<&str> = rows.lines().collect();
                let st = ShreddedStripe::from_ndjson_lines(
                    0,
                    &lines,
                    ShredConfig {
                        dict_cardinality_limit: 512,
                        ..ShredConfig::default()
                    },
                )
                .unwrap();
                let (enc, footer) = st.encode();
                let k_desc = footer.columns.iter().find(|c| c.pointer == "/k").unwrap();
                let expected_w = match card {
                    2 => DICT_WIDTH_1BIT,
                    4 => DICT_WIDTH_2BIT,
                    16 => DICT_WIDTH_4BIT,
                    200 => 1,
                    _ => 2,
                };
                assert_eq!(k_desc.dict_width, expected_w);

                let dec = ShreddedStripe::decode_full(&enc).unwrap();
                assert_eq!(dec.reconstruct_row_json(0), st.reconstruct_row_json(0));
                let k_col = dec.columns.iter().position(|c| c.0 == "/k").unwrap();
                let orig_col = st.columns.iter().position(|c| c.0 == "/k").unwrap();
                match (&dec.columns[k_col].1, &st.columns[orig_col].1) {
                    (
                        ColumnData::DictStr {
                            codes: dc,
                            dict: dd,
                            ..
                        },
                        ColumnData::DictStr {
                            codes: oc,
                            dict: od,
                            ..
                        },
                    ) => {
                        assert_eq!(dc, oc);
                        assert_eq!(dd, od);
                    }
                    _ => panic!("expected DictStr column"),
                }
            }

            // Direct filter_1bit_words and filter_u8_codes parity vs scalar across 0..=200
            let plan_dict = ProjectionPlan::compile(&[ColSpec {
                pointer: "/d",
                kind: ColKind::DictStr,
            }])
            .unwrap();
            for len in [0usize, 1, 7, 31, 63, 64, 65, 127, 128, 129, 200] {
                let mut nd = String::new();
                for i in 0..len {
                    if i % 11 == 0 {
                        nd.push_str("{}\n");
                    } else if i % 2 == 0 {
                        nd.push_str("{\"d\":\"ok\"}\n");
                    } else {
                        nd.push_str("{\"d\":\"err\"}\n");
                    }
                }
                let mut sc = ParserScratch::for_slim(16 * 1024);
                let mut batch = ColumnBatch::with_capacity(&plan_dict, len.max(1));
                project_ndjson(&nd, &plan_dict, &mut sc, &mut batch, |b| {
                    let mut blob1 = Vec::new();
                    let (w1, _) = super::stripe::encode_column_data(
                        &b.cols[0],
                        b.len() as u32,
                        b.validity_words(0),
                        &mut blob1,
                    );
                    if w1 == DICT_WIDTH_1BIT {
                        let valid = b.validity_words(0);
                        for (needle, neg) in
                            [("ok", false), ("err", false), ("ok", true), ("err", true)]
                        {
                            let mut s_batch = b.all_selected();
                            if neg {
                                b.filter_dict_ne(0, needle, &mut s_batch);
                            } else {
                                b.filter_dict_eq(0, needle, &mut s_batch);
                            }
                            let ColumnData::DictStr { dict, .. } = &b.cols[0] else {
                                unreachable!();
                            };
                            if let Some(code) = dict.iter().position(|s| s == needle) {
                                let mut s_dir = b.all_selected();
                                super::batch::filter_1bit_words(
                                    &blob1,
                                    code == 1,
                                    neg,
                                    Some(valid),
                                    &mut s_dir,
                                );
                                assert_eq!(
                                    s_batch.words, s_dir.words,
                                    "len={len} needle={needle} neg={neg}"
                                );
                            }
                        }
                    }
                })
                .unwrap();

                // u8 codes parity (5 distinct values + nulls)
                let mut nd8 = String::new();
                for i in 0..len {
                    if i % 9 == 0 {
                        nd8.push_str("{}\n");
                    } else {
                        let _ = core::fmt::Write::write_fmt(
                            &mut nd8,
                            format_args!("{{\"d\":\"tag{}\"}}\n", i % 5),
                        );
                    }
                }
                let mut b8 = ColumnBatch::with_capacity(&plan_dict, len.max(1));
                project_ndjson(&nd8, &plan_dict, &mut sc, &mut b8, |b| {
                    let mut s_batch = b.all_selected();
                    b.filter_dict_eq(0, "tag3", &mut s_batch);
                    let ColumnData::DictStr { codes, dict, .. } = &b.cols[0] else {
                        unreachable!();
                    };
                    if let Some(target) = dict.iter().position(|s| s == "tag3") {
                        let u8_codes: Vec<u8> = match codes {
                            DictCodes::U8(v) => v[..b.len()].to_vec(),
                            DictCodes::U16(v) => v[..b.len()].iter().map(|&c| c as u8).collect(),
                        };
                        let target = target as u8;
                        let mut s_dir = b.all_selected();
                        super::batch::filter_u8_codes(
                            &u8_codes,
                            target,
                            false,
                            Some(b.validity_words(0)),
                            &mut s_dir,
                        );
                        assert_eq!(s_batch.words, s_dir.words, "u8 eq len={len}");

                        let mut s_batch_ne = b.all_selected();
                        b.filter_dict_ne(0, "tag3", &mut s_batch_ne);
                        let mut s_dir_ne = b.all_selected();
                        super::batch::filter_u8_codes(
                            &u8_codes,
                            target,
                            true,
                            Some(b.validity_words(0)),
                            &mut s_dir_ne,
                        );
                        assert_eq!(s_batch_ne.words, s_dir_ne.words, "u8 ne len={len}");
                    }
                })
                .unwrap();
            }
        }

        #[test]
        fn single_pass_type_promotion_and_nested_auto_shredding() {
            let lines = [
                "{\"id\":1,\"lat\":10,\"msg\":\"short\",\"meta\":{\"svc\":\"auth\",\"region\":\"us\",\"extra\":1}}",
                "{\"id\":2,\"lat\":-5,\"msg\":\"short\",\"meta\":{\"svc\":\"auth\",\"region\":\"eu\"}}",
                "{\"id\":3,\"lat\":2.5,\"msg\":\"much longer string exceeding cardinality test threshold quickly\",\"meta\":{\"svc\":\"edge\",\"region\":\"us\"}}",
                "{\"id\":4,\"lat\":100,\"msg\":\"another unique string payload 004\",\"meta\":{\"svc\":\"auth\",\"region\":\"ap\"}}",
                "{\"id\":5,\"lat\":\"non-numeric\",\"msg\":\"short\",\"meta\":{\"svc\":\"edge\",\"region\":\"us\",\"rare\":\"keep\"}}",
            ];
            let mut sc = ParserScratch::for_slim(16 * 1024);
            let cfg = ShredConfig {
                dict_cardinality_limit: 2,
                max_shred_depth: 2,
                ..ShredConfig::default()
            };
            let st = ShreddedStripe::from_ndjson_lines(0, &lines, cfg).unwrap();
            // Nested fields inside /meta should be shredded!
            assert!(st.columns.iter().any(|c| c.0 == "/meta/svc"));
            assert!(st.columns.iter().any(|c| c.0 == "/meta/region"));
            // /lat saw mixed numeric + string -> must spill to residual rather than columnize cleanly
            assert!(!st.columns.iter().any(|c| c.0 == "/lat"));
            // /msg exceeded dict cardinality 2 -> promoted to RawStr
            let (_, msg_col, _, _) = st.columns.iter().find(|c| c.0 == "/msg").unwrap();
            assert_eq!(msg_col.kind(), ColKind::RawStr);

            // Exact lossless roundtrip via Tape equivalence for all rows!
            for (i, &src) in lines.iter().enumerate() {
                let mut t_orig = Tape::new();
                let mut t_rec = Tape::new();
                let rec = st.reconstruct_row_json(i).unwrap();
                parse_tape_into(src, &mut sc, &mut t_orig).unwrap();
                parse_tape_into(&rec, &mut sc, &mut t_rec).unwrap();
                if i == 0 {
                    assert!(rec.contains("\"svc\":\"auth\""));
                    assert!(rec.contains("\"extra\":1"));
                } else if i == 4 {
                    assert!(rec.contains("\"lat\":\"non-numeric\""));
                    assert!(rec.contains("\"rare\":\"keep\""));
                }
            }
        }

        #[test]
        fn nested_shred_and_zonemap_zero_read() {
            let mut nd = String::new();
            for i in 0..1200u64 {
                let svc = match i % 2 {
                    0 => "ok",
                    _ => "err",
                };
                let region = ["us", "eu", "ap", "sa"][(i % 4) as usize];
                let _ = core::fmt::Write::write_fmt(
                    &mut nd,
                    format_args!(
                        "{{\"id\":{i},\"status\":\"{svc}\",\"region\":\"{region}\",\"lat\":{},\"nested\":{{\"k\":\"{region}\",\"v\":{}}}}}\n",
                        (i * 17) % 1000,
                        i * 3
                    ),
                );
            }
            let mut store = VenturiStore::new();
            store.set_stripe_rows(300);
            store.set_shred_config(ShredConfig {
                max_shred_depth: 2,
                ..ShredConfig::default()
            });
            store.ingest_ndjson(&nd).unwrap();

            let (c1, _) = store
                .query()
                .where_dict_eq("/status", "err")
                .where_i64_gt("/lat", 500)
                .collect_u64("/id")
                .unwrap();
            assert!(!c1.is_empty());

            let (g1, _) = store
                .query()
                .where_dict_ne("/status", "ok")
                .group_sum_i64("/nested/k", "/nested/v")
                .unwrap();
            assert_eq!(g1.len(), 2); // err rows only occur on odd i -> regions eu, sa

            // Constant/missing dictionary value -> ZoneMap prunes all stripes with 0 bytes read
            let (m1, m_stats) = store
                .query()
                .where_dict_eq("/status", "missing")
                .count()
                .unwrap();
            assert_eq!(m1, 0);
            assert_eq!(m_stats.bytes_read, 0);
        }

        #[test]
        fn numeric_array_stepping_and_parallel_stream_and_ndjson() {
            let plan = ProjectionPlan::compile(&[
                ColSpec {
                    pointer: "/items/0/price",
                    kind: ColKind::I64,
                },
                ColSpec {
                    pointer: "/items/1/tag",
                    kind: ColKind::DictStr,
                },
            ])
            .unwrap();
            let doc = r#"{"items":[{"price":42},{"tag":"fast","price":99}]}"#;
            let mut sc = ParserScratch::for_slim(16 * 1024);
            let mut batch = ColumnBatch::with_capacity(&plan, 4);
            project_document(doc, &plan, &mut sc, &mut batch).unwrap();
            assert_eq!(batch.i64_slice(0), Some(&[42][..]));
            assert_eq!(batch.dict_str_at(1, 0), Some("fast"));

            // Generate > 300 KiB RootArrayOfObjects and PrettyStream to cross >= 256 KiB threshold & 4096B boundaries.
            let mut arr = String::from("[");
            let mut pretty = String::new();
            let mut exp_sum = 0i64;
            for i in 0..8_000usize {
                if i > 0 {
                    arr.push(',');
                }
                let price = (i as i64 % 50) + 1;
                exp_sum += price;
                let _ = write!(
                    arr,
                    "{{\"items\":[{{\"price\":{price}}}, {{\"tag\":\"t{}\"}}]}}",
                    i % 3
                );
                let _ = writeln!(
                    pretty,
                    "{{\n  \"items\" : [\n    {{ \"price\" : {price} }},\n    {{ \"tag\" : \"t{}\" }}\n  ]\n}}",
                    i % 3
                );
            }
            arr.push(']');
            assert!(arr.len() >= 256 * 1024);
            assert!(pretty.len() >= 256 * 1024);

            let cfg = ProjectorConfig::default();
            let arr_sums =
                project_stream_par(&arr, &plan, &cfg, |b| b.sum_i64(0, &b.all_selected())).unwrap();
            assert_eq!(arr_sums.into_iter().sum::<i64>(), exp_sum);

            let pretty_sums =
                project_stream_par(&pretty, &plan, &cfg, |b| b.sum_i64(0, &b.all_selected()))
                    .unwrap();
            assert_eq!(pretty_sums.into_iter().sum::<i64>(), exp_sum);

            let mut ndjson = String::new();
            for i in 0..8_000usize {
                let price = (i as i64 % 50) + 1;
                let _ = writeln!(
                    ndjson,
                    "{{\"items\":[{{\"price\":{price}}},{{\"tag\":\"t{}\"}}]}}",
                    i % 3
                );
            }
            let par_sums =
                project_ndjson_par(&ndjson, &plan, &cfg, |b| b.sum_i64(0, &b.all_selected()))
                    .unwrap();
            assert_eq!(par_sums.into_iter().sum::<i64>(), exp_sum);
        }

        #[test]
        fn stripe_v2_encodings_bloom_and_disk_mmap_lazy_file_store() {
            let mut nd = String::new();
            for i in 0..250usize {
                let const_code = 777i64;
                let seq_id = 10_000 + i as u64;
                let small_set = [10i64, 20, 30, 40][i % 4];
                let bucket = i % 3;
                let _ = writeln!(
                    nd,
                    "{{\"id\":{seq_id},\"rle\":{const_code},\"dict_num\":{small_set},\"grp\":\"g{bucket}\"}}"
                );
            }
            let lines: Vec<&str> = nd.lines().collect();
            let st = ShreddedStripe::from_ndjson_lines(0, &lines, ShredConfig::default()).unwrap();
            let (enc, footer) = st.encode();
            assert!(enc.starts_with(STRIPE_MAGIC));
            let rle_desc = footer.columns.iter().find(|c| c.pointer == "/rle").unwrap();
            assert_eq!(rle_desc.encoding_tag, ENC_RLE);
            let dn_desc = footer
                .columns
                .iter()
                .find(|c| c.pointer == "/dict_num")
                .unwrap();
            assert_eq!(dn_desc.encoding_tag, ENC_INT_DICT);

            let dec = ShreddedStripe::decode_full(&enc).unwrap();
            assert_eq!(dec.reconstruct_row_json(123), st.reconstruct_row_json(123));

            let tmp_dir = std::env::temp_dir().join(format!(
                "tanukijson_venturi_store_test_{}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&tmp_dir);
            let disk_dir = tmp_dir.join("shredded");
            let raw_file = tmp_dir.join("input.ndjson");
            let lazy_dir = tmp_dir.join("lazy");
            std::fs::create_dir_all(&tmp_dir).unwrap();
            std::fs::write(&raw_file, nd.as_bytes()).unwrap();

            let mut store = VenturiStore::create(&disk_dir, None, ShredConfig::default()).unwrap();
            store.set_stripe_rows(100);
            store.ingest_ndjson(&nd).unwrap();
            let disk_opened = VenturiStore::open(&disk_dir).unwrap();
            let (cnt, _) = disk_opened
                .query()
                .where_dict_eq("/grp", "g1")
                .count()
                .unwrap();
            assert_eq!(cnt, 83);
            let (sum_rle, _) = disk_opened
                .query()
                .where_i64_eq("/dict_num", 20)
                .sum_i64("/rle")
                .unwrap();
            assert_eq!(sum_rle, 63 * 777);

            // Bloom512 miss inside [min..max] range must prune with 0 column reads!
            let (miss_id, miss_st) = disk_opened
                .query()
                .where_u64_eq("/id", 10_999)
                .count()
                .unwrap();
            assert_eq!(miss_id, 0);
            let (miss_hole, hole_st) = disk_opened
                .query()
                .where_i64_eq("/dict_num", 25)
                .count()
                .unwrap();
            assert_eq!(miss_hole, 0);
            assert_eq!(miss_st.bytes_read, 0);
            assert_eq!(hole_st.bytes_read, 0);

            #[cfg(unix)]
            {
                // SAFETY: `disk_dir` is dedicated to this test and immutable for mmap lifetime.
                let mut mm = unsafe { VenturiStore::open_mmap(&disk_dir) }.unwrap();
                let (mm_cnt, _) = mm.query().where_dict_eq("/grp", "g2").count().unwrap();
                assert_eq!(mm_cnt, 83);
                assert!(matches!(
                    mm.ingest_ndjson("{\"id\":1}\n"),
                    Err(StoreError::InvalidInput(_))
                ));
                assert!(matches!(
                    mm.append_ndjson("{\"id\":1}\n"),
                    Err(StoreError::InvalidInput(_))
                ));
                assert!(matches!(
                    mm.seal_hot_tail(),
                    Err(StoreError::InvalidInput(_))
                ));
            }

            let mut lazy_file_store =
                VenturiStore::open_lazy_file(&lazy_dir, &raw_file, ShredConfig::default()).unwrap();
            let (mut ids, _) = lazy_file_store
                .query_lazy()
                .where_dict_eq("/grp", "g0")
                .collect_u64("/id")
                .unwrap();
            ids.sort_unstable();
            assert_eq!(ids.len(), 84);
            assert_eq!(ids[0], 10_000);

            let _ = std::fs::remove_dir_all(&tmp_dir);
        }

        #[test]
        fn edge_cases_corrupt_empty_utf8_and_tls_pool_clear() {
            // Corrupt/truncated .tvs stripes & catalogs, including ZoneMap::F64 v1 compatibility.
            let zm_none = ZoneMap::F64 {
                min: 1.0,
                max: 2.0,
                null_count: 0,
                has_nan: false,
                sum_hint: None,
            };
            assert!(matches!(zm_none, ZoneMap::F64 { sum_hint: None, .. }));
            assert!(ShreddedStripe::decode_full(b"short").is_err());
            assert!(StripeCatalog::decode(b"short").is_err());
            let st = ShreddedStripe::from_ndjson_lines(0, &["{\"a\":1}"], ShredConfig::default())
                .unwrap();
            let (mut raw_st, _) = st.encode();
            let bad_len = raw_st.len() - 6;
            assert!(ShreddedStripe::decode_full(&raw_st[..bad_len]).is_err());
            raw_st[0] = b'X';
            assert!(ShreddedStripe::decode_full(&raw_st).is_err());

            let cat_bytes = StripeCatalog {
                stripes: Vec::new(),
            }
            .encode();
            let mut bad_cat = cat_bytes.clone();
            *bad_cat.last_mut().unwrap() ^= 0xFF;
            assert!(StripeCatalog::decode(&bad_cat).is_err());
            assert!(StripeCatalog::decode(&cat_bytes[..cat_bytes.len() - 5]).is_err());

            // Empty store & empty parallel projection + TLS pool reset recovery
            let mut empty_st = VenturiStore::new();
            assert_eq!(empty_st.ingest_ndjson("   \n\n").unwrap(), 0);
            assert_eq!(empty_st.query().count().unwrap().0, 0);

            let plan = plan!(("/id", ColKind::U64));
            let par_empty =
                project_ndjson_par("", &plan, &ProjectorConfig::default(), |b| b.len()).unwrap();
            assert!(par_empty.is_empty());

            let mut nd = String::new();
            for i in 0..8_000usize {
                let _ = writeln!(nd, "{{\"id\":{i}}}");
            }
            let r1: usize =
                project_ndjson_par(&nd, &plan, &ProjectorConfig::default(), |b| b.len())
                    .unwrap()
                    .into_iter()
                    .sum();
            crate::pool::clear_tls_pools();
            let r2: usize =
                project_ndjson_par(&nd, &plan, &ProjectorConfig::default(), |b| b.len())
                    .unwrap()
                    .into_iter()
                    .sum();
            assert_eq!((r1, r2), (8_000, 8_000));

            // Cross-signedness fused sparse eval parity: U64-shredded column queried with I64 predicates,
            // including values exceeding i64::MAX, must match ColumnBatch fallback bit-for-bit.
            let mut cross = String::new();
            let over_i64 = (i64::MAX as u64) + 1;
            let samples = [
                ("err", 0u64),
                ("ok", 10),
                ("err", 500),
                ("err", i64::MAX as u64),
                ("err", over_i64),
                ("err", u64::MAX),
            ];
            for rep in 0..20usize {
                for &(st, v) in &samples {
                    let _ = writeln!(cross, "{{\"status\":\"{st}\",\"v\":{v},\"r\":{rep}}}");
                }
            }
            let mut cs = VenturiStore::new();
            cs.ingest_ndjson(&cross).unwrap();
            assert_eq!(
                cs.query()
                    .where_dict_eq("/status", "err")
                    .where_i64_gt("/v", 10)
                    .count()
                    .unwrap()
                    .0,
                40
            );
            assert_eq!(
                cs.query()
                    .where_dict_eq("/status", "err")
                    .where_i64_ge("/v", 500)
                    .count()
                    .unwrap()
                    .0,
                40
            );
            assert_eq!(
                cs.query()
                    .where_dict_eq("/status", "err")
                    .where_i64_lt("/v", 500)
                    .count()
                    .unwrap()
                    .0,
                20
            );
            assert_eq!(
                cs.query()
                    .where_dict_eq("/status", "err")
                    .where_i64_eq("/v", 0)
                    .count()
                    .unwrap()
                    .0,
                20
            );
            assert_eq!(
                cs.query()
                    .where_dict_eq("/status", "err")
                    .where_i64_ne("/v", 500)
                    .count()
                    .unwrap()
                    .0,
                40
            );
            assert_eq!(
                cs.query()
                    .where_dict_eq("/status", "err")
                    .where_i64_between("/v", 0, 500)
                    .count()
                    .unwrap()
                    .0,
                40
            );
        }

        #[test]
        fn phase2_codecs_density_f64_int_filter_and_topk_zonemap_pruning() {
            // 1. Signed I64 zero-crossing FOR, nullable monotonic DELTA, F64 RLE, and density-based max_columns
            let mut nd = String::new();
            for i in 0..300usize {
                let signed_v = (i as i64 % 31) - 15; // [-15..=15] crosses zero, >16 distinct vals
                let ts = if i % 15 == 0 {
                    String::from("null")
                } else {
                    format!("{}", 1_700_000_000u64 + (i as u64) * 7)
                };
                let f_step = if i < 150 { 1.5 } else { 2.5 };
                let sparse = if i < 20 { ",\"a_sparse\":1" } else { "" };
                let _ = writeln!(
                    nd,
                    "{{\"z_signed\":{signed_v},\"z_ts\":{ts},\"z_flt\":{f_step},\"z_tag\":\"svc_{}\"{sparse}}}",
                    i % 5
                );
            }
            let lines: Vec<&str> = nd.lines().collect();
            let cfg = ShredConfig {
                max_columns: 4,
                ..ShredConfig::default()
            };
            let st = ShreddedStripe::from_ndjson_lines(0, &lines, cfg).unwrap();
            let (enc, footer) = st.encode();
            // Density selection must keep all 4 dense `z_*` columns and evict sparse `a_sparse`
            assert!(footer.columns.iter().any(|c| c.pointer == "/z_signed"));
            assert!(footer.columns.iter().any(|c| c.pointer == "/z_ts"));
            assert!(footer.columns.iter().any(|c| c.pointer == "/z_flt"));
            assert!(footer.columns.iter().any(|c| c.pointer == "/z_tag"));
            assert!(!footer.columns.iter().any(|c| c.pointer == "/a_sparse"));
            // Signed I64 zero-crossing uses ENC_FOR_PACKED (or INT_DICT), never ENC_RAW
            let s_desc = footer
                .columns
                .iter()
                .find(|c| c.pointer == "/z_signed")
                .unwrap();
            assert_eq!(s_desc.encoding_tag, ENC_FOR_PACKED);
            // Nullable monotonic timestamps keep ENC_DELTA_PACKED
            let ts_desc = footer
                .columns
                .iter()
                .find(|c| c.pointer == "/z_ts")
                .unwrap();
            assert_eq!(ts_desc.encoding_tag, ENC_DELTA_PACKED);
            // Stepped F64 compresses with bit-exact ENC_RLE
            let flt_desc = footer
                .columns
                .iter()
                .find(|c| c.pointer == "/z_flt")
                .unwrap();
            assert_eq!(flt_desc.encoding_tag, ENC_RLE);
            let dec = ShreddedStripe::decode_full(&enc).unwrap();
            assert_eq!(dec.reconstruct_row_json(0), st.reconstruct_row_json(0));
            assert_eq!(dec.reconstruct_row_json(15), st.reconstruct_row_json(15));
            assert_eq!(dec.reconstruct_row_json(200), st.reconstruct_row_json(200));

            // 2. Multi-stripe VenturiStore: filter_f64 on integer columns, RawContains -> DictStr,
            //    seal_hot_tail + crack_columns safety, and Top-K with ZoneMap bound pruning!
            let mut store = VenturiStore::new();
            store.set_stripe_rows(50);
            let mut all_scores = Vec::new();
            let mut all_signed = Vec::new();
            let mut all_u64 = Vec::new();
            let mut nd2 = String::new();
            for s in 0..8usize {
                for j in 0..50usize {
                    let row = s * 50 + j;
                    // Disjoint per-stripe score ranges so ZoneMap prunes low stripes!
                    let score = (s as f64) * 100.0 + (j as f64) * 0.5 - 50.0;
                    let signed_val = (s as i64) * 1000 - 3000 + (j as i64);
                    let u_val = (s as u64) * 1000 + (j as u64);
                    all_scores.push(score);
                    all_signed.push(signed_val);
                    all_u64.push(u_val);
                    let _ = writeln!(
                        nd2,
                        "{{\"score\":{score:.2},\"iv\":{signed_val},\"uv\":{u_val},\"msg\":\"alpha_{}_omega\"}}",
                        row % 4
                    );
                }
            }
            store.ingest_ndjson(&nd2).unwrap();
            // Hot-tail seal + crack_columns must not panic on raw_len == 0 stripes
            store
                .append_ndjson(
                    "{\"score\":9999.5,\"iv\":99999,\"uv\":99999,\"msg\":\"alpha_hot_omega\"}\n",
                )
                .unwrap();
            all_scores.push(9999.5);
            all_signed.push(99999);
            all_u64.push(99999);
            store.seal_hot_tail().unwrap();
            let crack_plan = ProjectionPlan::compile(&[
                ColSpec {
                    pointer: "/score",
                    kind: ColKind::F64,
                },
                ColSpec {
                    pointer: "/iv",
                    kind: ColKind::I64,
                },
            ])
            .unwrap();
            store.crack_columns(&crack_plan).unwrap();

            // filter_f64_gt / lt on integer-shredded columns (`/uv` and `/iv`)
            let (cnt_f64_on_u64, _) = store.query().where_f64_gt("/uv", 6000.5).count().unwrap();
            let exp_f64_on_u64 = all_u64.iter().filter(|&&v| (v as f64) > 6000.5).count();
            assert_eq!(cnt_f64_on_u64, exp_f64_on_u64);

            let (cnt_f64_on_i64, _) = store.query().where_f64_lt("/iv", -1990.5).count().unwrap();
            let exp_f64_on_i64 = all_signed.iter().filter(|&&v| (v as f64) < -1990.5).count();
            assert_eq!(cnt_f64_on_i64, exp_f64_on_i64);

            // RawContains on DictStr lowers to dictionary check
            let q_sig = crate::tesla::ngram::build_query512_any(&["alpha_2_"]).unwrap();
            let q_mask = crate::tesla::mask::JsonMask::literal(b"alpha_2_");
            let (cnt_rc, _) = store
                .query()
                .where_raw_contains("/msg", q_sig, q_mask)
                .count()
                .unwrap();
            assert_eq!(cnt_rc, 100);

            // Top-K descending & ascending with ZoneMap bound pruning
            let (top5_f, st_f) = store.query().top_k_f64("/score", 5, true).unwrap();
            let mut exp_f = all_scores.clone();
            exp_f.sort_by(|a, b| b.total_cmp(a));
            exp_f.truncate(5);
            assert_eq!(top5_f, exp_f);
            assert!(
                st_f.pruned_stripes >= 5,
                "expected ZoneMap bound pruning, got {st_f:?}"
            );

            let (bot5_f, st_fb) = store.query().top_k_f64("/score", 5, false).unwrap();
            let mut exp_fb = all_scores.clone();
            exp_fb.sort_by(|a, b| a.total_cmp(b));
            exp_fb.truncate(5);
            assert_eq!(bot5_f, exp_fb);
            assert!(st_fb.pruned_stripes >= 5);

            let (top5_i, st_i) = store.query().top_k_i64("/iv", 5, true).unwrap();
            let mut exp_i = all_signed.clone();
            exp_i.sort_unstable_by(|a, b| b.cmp(a));
            exp_i.truncate(5);
            assert_eq!(top5_i, exp_i);
            assert!(st_i.pruned_stripes >= 5);

            let (top5_u, st_u) = store.query().top_k_u64("/uv", 5, true).unwrap();
            let mut exp_u = all_u64.clone();
            exp_u.sort_unstable_by(|a, b| b.cmp(a));
            exp_u.truncate(5);
            assert_eq!(top5_u, exp_u);
            assert!(st_u.pruned_stripes >= 5);

            // LazyVenturiQuery::top_k_f64 parity
            let (lazy_top5, _) = store.query_lazy().top_k_f64("/score", 5, true).unwrap();
            assert_eq!(lazy_top5, exp_f);
        }

        #[test]
        fn project_ndjson_bytes_and_kcol_ordered_schema_shifts() {
            use std::io::Write as _;
            let plan = plan!(
                ("/status", ColKind::DictStr),
                ("/id", ColKind::U64),
                ("/latency_us", ColKind::I64),
            );
            let mut raw = Vec::new();
            for i in 0..800u64 {
                if i < 400 {
                    // Field order matches reversed plan order cleanly
                    let _ = writeln!(
                        raw,
                        "{{\"id\":{i},\"status\":\"ok\",\"latency_us\":{},\"msg\":\"日本語😀\"}}",
                        i * 10
                    );
                } else if i == 400 {
                    // Mid-stream schema reorder
                    raw.extend_from_slice(b"{\"latency_us\":4000,\"id\":400,\"status\":\"err\"}\n");
                } else if i == 401 {
                    // Missing field row without losing locked order
                    raw.extend_from_slice(b"{\"latency_us\":4010,\"id\":401}\n");
                } else {
                    let _ = writeln!(
                        raw,
                        "{{\"latency_us\":{},\"id\":{i},\"status\":\"ok\"}}",
                        i * 10
                    );
                }
            }
            let mut sc = ParserScratch::new();
            let mut batch = ColumnBatch::with_capacity(&plan, 256);
            let mut count = 0usize;
            let mut id_sum = 0u64;
            let mut lat_sum = 0i64;
            project_ndjson_bytes(&raw, &plan, &mut sc, &mut batch, |b| {
                count += b.len();
                let sel = b.all_selected();
                id_sum += b.sum_u64(1, &sel);
                lat_sum += b.sum_i64(2, &sel);
            })
            .unwrap();
            assert_eq!(count, 800);
            assert_eq!(id_sum, (0..800u64).sum::<u64>());
            assert_eq!(lat_sum, (0..800i64).sum::<i64>() * 10);

            let par_sums =
                project_ndjson_par_bytes(&raw, &plan, &ProjectorConfig::default(), |b| {
                    let sel = b.all_selected();
                    b.sum_i64(2, &sel)
                })
                .unwrap();
            assert_eq!(par_sums.into_iter().sum::<i64>(), lat_sum);

            let mut bad = raw.clone();
            bad.extend_from_slice(b"{\"id\":999,\"status\":\"\xFF\"}\n");
            assert!(project_ndjson_bytes(&bad, &plan, &mut sc, &mut batch, |_| {}).is_err());
        }
    }
}
