// SPDX-License-Identifier: Apache-2.0

//! Venturi Architecture Benchmark & Falsification Suite (Experiments E1-E6).
//!
//! Covers all 4 runtime ablation toggles with strict parity checks against `Tape` / `JsonMask`:
//! - `VENTURI_ABLATE_SOA=1`: disables L1/L2 `ColumnBatch` SoA batching (`batch_rows = 1`)
//! - `VENTURI_ABLATE_VAULT=1`: disables Stage-1 bitmask Subtree Vaulting on skipped objects
//! - `VENTURI_ABLATE_ZONEMAP=1`: disables `ZoneMap` stripe pruning and metadata `sum_hint`
//! - `VENTURI_ABLATE_ESC_GATE=1`: disables zero-copy `M_esc` gate on clean UTF-8 strings
//!
//! ```text
//! cargo run --release --example venturi_bench
//! ```

use std::fmt::Write as _;
use std::time::Instant;

use tanukijson::tesla::{
    DEFAULT_BLOCK_BYTES, JsonMask, PackBuilder, build_query512, scan_ndjson_tape,
};
use tanukijson::venturi::{
    ColKind, ColSpec, ColumnBatch, ProjectionPlan, ProjectorConfig, VenturiStore,
    project_document_with_config, project_ndjson_with_config, project_stream_with_config,
};
use tanukijson::{ParserScratch, Tape, parse_tape_into};

fn env_flag(name: &str) -> bool {
    std::env::var(name).map(|v| v == "1").unwrap_or(false)
}

fn best_of<T>(rounds: usize, mut f: impl FnMut() -> T) -> (f64, T) {
    let mut best = f64::MAX;
    let mut last = None;
    for _ in 0..rounds {
        let t = Instant::now();
        let val = f();
        best = best.min(t.elapsed().as_secs_f64());
        last = Some(val);
    }
    (best, last.unwrap())
}

fn build_e1_e2_corpus(records: usize) -> (String, usize, usize, i64, i64) {
    let mut out = String::with_capacity(records * 155);
    let mut err_count = 0usize;
    let mut dense_count = 0usize;
    let mut dense_sum = 0i64;
    let mut full_sum = 0i64;
    for i in 0..records {
        let is_err = i % 200 == 42;
        let status = if is_err {
            err_count += 1;
            "error"
        } else {
            "ok"
        };
        let code = if i % 10 < 3 { 503 } else { 200 };
        let latency = ((i * 37) % 9_000) as i64;
        full_sum += latency;
        if code != 200 {
            dense_count += 1;
            dense_sum += latency;
        }
        let region = if i % 333 == 5 {
            "eu-west-1"
        } else {
            "us-east-1"
        };
        let _ = writeln!(
            out,
            "{{\"id\":{i},\"ts\":{},\"service\":\"auth-gw-{}\",\"status\":\"{status}\",\"code\":{code},\"latency_us\":{latency},\"region\":\"{region}\"}}",
            1_700_000_000u64 + i as u64,
            i % 16,
        );
    }
    (out, err_count, dense_count, dense_sum, full_sum)
}

fn main() {
    let ablate_soa = env_flag("VENTURI_ABLATE_SOA");
    let ablate_vault = env_flag("VENTURI_ABLATE_VAULT");
    let ablate_zonemap = env_flag("VENTURI_ABLATE_ZONEMAP");
    let ablate_esc_gate = env_flag("VENTURI_ABLATE_ESC_GATE");

    let cfg = ProjectorConfig {
        ablate_soa,
        ablate_vault,
        ablate_esc_gate,
        ..ProjectorConfig::default()
    };

    println!("== Venturi Architecture Falsification Suite (std) ==");
    println!(
        "   ablations: soa={ablate_soa} vault={ablate_vault} zonemap={ablate_zonemap} esc_gate={ablate_esc_gate}\n"
    );

    // -----------------------------------------------------------------------
    // E1 — Uniform 1/200 Dispersion (Tesla .tvj Block-64K vs Venturi Tier 2)
    // -----------------------------------------------------------------------
    let records = 400_000usize;
    let (ndjson, exp_err_count, exp_dense_cnt, exp_dense_sum, exp_full_sum) =
        build_e1_e2_corpus(records);
    let bytes = ndjson.len();
    println!(
        "[E1] Uniform 1/200 ({records} docs, {:.2} MB, NO clustering)",
        bytes as f64 / 1e6
    );

    let (tvj_build_s, tvj_store) = best_of(1, || {
        let mut pb = PackBuilder::new();
        pb.add_ndjson_blocks(ndjson.as_bytes(), DEFAULT_BLOCK_BYTES);
        pb.finish()
    });
    let q_err = build_query512(r#""status":"error""#).unwrap();
    let m_err = JsonMask::literal(br#""status":"error""#).unwrap();
    let (tvj_q_s, (tvj_ids, tvj_stats)) = best_of(5, || {
        tvj_store
            .block_query(Some(&q_err), Some(&m_err), |line, _, _, _| {
                tanukijson::tesla::extract_u64_after_key(line.as_bytes(), br#""id":"#)
            })
            .unwrap()
    });
    assert_eq!(tvj_ids.len(), exp_err_count);

    let mut store = VenturiStore::new();
    let (ven_build_s, _) = best_of(1, || store.ingest_ndjson(&ndjson).unwrap());
    let (ven_q_s, (ven_ids, ven_stats)) = best_of(5, || {
        store
            .query()
            .ablate_zonemap(ablate_zonemap)
            .where_dict_eq("/status", "error")
            .collect_u64("/id")
            .unwrap()
    });
    assert_eq!(ven_ids.len(), exp_err_count);
    println!(
        "   Tesla .tvj Block-64K:   build {:6.2} ms | query {:6.2} ms | read {:6.2} MB ({:.1}%)",
        tvj_build_s * 1000.0,
        tvj_q_s * 1000.0,
        tvj_stats.bytes_read as f64 / 1e6,
        100.0 * tvj_stats.bytes_read as f64 / bytes as f64
    );
    println!(
        "   Venturi Tier 2 Stripes: build {:6.2} ms | query {:6.2} ms | read {:6.2} MB ({:.2}%) | catalog {:.2} KB",
        ven_build_s * 1000.0,
        ven_q_s * 1000.0,
        ven_stats.bytes_read as f64 / 1e6,
        100.0 * ven_stats.bytes_read as f64 / bytes as f64,
        ven_stats.catalog_bytes as f64 / 1e3
    );
    let (mm_s, (mm_val, mm_stats)) = best_of(5, || {
        store
            .query()
            .ablate_zonemap(ablate_zonemap)
            .min_max_i64("/latency_us")
            .unwrap()
    });
    assert_eq!(mm_val, Some((0, 8_999)));
    println!(
        "   Venturi ZoneMap MIN/MAX: {:6.3} ms | read {:6} bytes\n",
        mm_s * 1000.0,
        mm_stats.bytes_read
    );

    // -----------------------------------------------------------------------
    // E2 — Dense Scan (30%) & Full Aggregation (100%)
    // -----------------------------------------------------------------------
    let (tape_s, tape_res) = best_of(5, || {
        scan_ndjson_tape(&ndjson, |tp| {
            let r = tp.root();
            let code = r.get("code").and_then(|v| v.as_i64())?;
            let lat = r.get("latency_us").and_then(|v| v.as_i64())?;
            Some((code, lat))
        })
        .unwrap()
    });
    let tape_dense_sum: i64 = tape_res
        .iter()
        .filter(|&&(c, _)| c != 200)
        .map(|&(_, l)| l)
        .sum();
    let tape_full_sum: i64 = tape_res.iter().map(|&(_, l)| l).sum();
    assert_eq!(tape_dense_sum, exp_dense_sum);
    assert_eq!(tape_full_sum, exp_full_sum);

    let plan_e2 = ProjectionPlan::compile(&[
        ColSpec {
            pointer: "/code",
            kind: ColKind::I64,
        },
        ColSpec {
            pointer: "/latency_us",
            kind: ColKind::I64,
        },
    ])
    .unwrap();
    let (ven_e2_s, (got_dense_cnt, got_dense_sum)) = best_of(5, || {
        let mut sc = ParserScratch::with_capacity(16 * 1024);
        let mut batch = ColumnBatch::with_capacity(&plan_e2, 2048);
        let (mut dc, mut ds) = (0usize, 0i64);
        project_ndjson_with_config(&ndjson, &plan_e2, cfg, &mut sc, &mut batch, |b| {
            let mut sel = b.all_selected();
            b.filter_i64_ne(0, 200, &mut sel);
            dc += sel.count_ones();
            ds += b.sum_i64(1, &sel);
        })
        .unwrap();
        (dc, ds)
    });
    assert_eq!(got_dense_cnt, exp_dense_cnt);
    assert_eq!(got_dense_sum, exp_dense_sum);

    let (ven_full_s, got_full_sum) = best_of(5, || {
        let plan_sum = ProjectionPlan::compile(&[ColSpec {
            pointer: "/latency_us",
            kind: ColKind::I64,
        }])
        .unwrap();
        let mut sc = ParserScratch::with_capacity(16 * 1024);
        let mut batch = ColumnBatch::with_capacity(&plan_sum, 2048);
        let mut s = 0i64;
        project_ndjson_with_config(&ndjson, &plan_sum, cfg, &mut sc, &mut batch, |b| {
            let sel = b.all_selected();
            s += b.sum_i64(0, &sel);
        })
        .unwrap();
        s
    });
    assert_eq!(got_full_sum, exp_full_sum);

    let cfg_ee = ProjectorConfig {
        unique_keys_early_exit: true,
        ..cfg
    };
    let (ven_ee_s, (ee_cnt, ee_sum)) = best_of(5, || {
        let mut sc = ParserScratch::with_capacity(16 * 1024);
        let mut batch = ColumnBatch::with_capacity(&plan_e2, 2048);
        let (mut dc, mut ds) = (0usize, 0i64);
        project_ndjson_with_config(&ndjson, &plan_e2, cfg_ee, &mut sc, &mut batch, |b| {
            let mut sel = b.all_selected();
            b.filter_i64_ne(0, 200, &mut sel);
            dc += sel.count_ones();
            ds += b.sum_i64(1, &sel);
        })
        .unwrap();
        (dc, ds)
    });
    assert_eq!((ee_cnt, ee_sum), (exp_dense_cnt, exp_dense_sum));

    let plan_grp = ProjectionPlan::compile(&[
        ColSpec {
            pointer: "/region",
            kind: ColKind::DictStr,
        },
        ColSpec {
            pointer: "/latency_us",
            kind: ColKind::I64,
        },
    ])
    .unwrap();
    let (ven_grp_s, grp_tot) = best_of(5, || {
        let mut sc = ParserScratch::with_capacity(16 * 1024);
        let mut batch = ColumnBatch::with_capacity(&plan_grp, 2048);
        let mut tot = 0i64;
        project_ndjson_with_config(&ndjson, &plan_grp, cfg_ee, &mut sc, &mut batch, |b| {
            let sel = b.all_selected();
            for (_, s, _) in b.group_sum_i64_dict(0, 1, &sel) {
                tot += s;
            }
        })
        .unwrap();
        tot
    });
    assert_eq!(grp_tot, exp_full_sum);

    println!("[E2] Dense Scan (30%), Full Aggregation (100%) & GROUP BY");
    println!(
        "   Tape 1T full parse:             {:6.2} ms ({:5.2} GB/s)",
        tape_s * 1000.0,
        (bytes as f64 / 1e9) / tape_s
    );
    println!(
        "   Venturi Tier 1 (30% strict):      {:6.2} ms ({:5.2} GB/s, {:.2}x vs Tape)",
        ven_e2_s * 1000.0,
        (bytes as f64 / 1e9) / ven_e2_s,
        tape_s / ven_e2_s
    );
    println!(
        "   Venturi Tier 1 (30% early-exit):  {:6.2} ms ({:5.2} GB/s, {:.2}x vs Tape)",
        ven_ee_s * 1000.0,
        (bytes as f64 / 1e9) / ven_ee_s,
        tape_s / ven_ee_s
    );
    println!(
        "   Venturi Tier 1 (100% SUM):        {:6.2} ms ({:5.2} GB/s, {:.2}x vs Tape)",
        ven_full_s * 1000.0,
        (bytes as f64 / 1e9) / ven_full_s,
        tape_s / ven_full_s
    );
    println!(
        "   Venturi Tier 1 (GROUP BY region): {:6.2} ms ({:5.2} GB/s, {:.2}x vs Tape)\n",
        ven_grp_s * 1000.0,
        (bytes as f64 / 1e9) / ven_grp_s,
        tape_s / ven_grp_s
    );

    // -----------------------------------------------------------------------
    // E3 — Syntax Immunity (Pretty-Print + \u006fr + Shadowed Keys)
    // -----------------------------------------------------------------------
    let e3_objs = 20_000usize;
    let mut e3_pretty = String::with_capacity(e3_objs * 220);
    let mut e3_expected = 0usize;
    for i in 0..e3_objs {
        let st = if i % 10 == 3 {
            e3_expected += 1;
            "err\\u006fr"
        } else {
            "ok"
        };
        let _ = writeln!(
            e3_pretty,
            "{{\n  \"id\" : {i},\n  \"status\" : \"{st}\",\n  \"payload\" : \"{{\\\"status\\\":\\\"ok\\\"}}\",\n  \"meta\" : {{ \"status\" : \"error\" }},\n  \"latency_us\" : {}\n}}",
            8000 + (i % 1500)
        );
    }
    let e3_plan = ProjectionPlan::compile(&[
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
    let (e3_s, e3_got) = best_of(3, || {
        let mut sc = ParserScratch::with_capacity(16 * 1024);
        let mut batch = ColumnBatch::with_capacity(&e3_plan, 2048);
        let mut cnt = 0usize;
        project_stream_with_config(&e3_pretty, &e3_plan, cfg, &mut sc, &mut batch, |b| {
            let mut sel = b.all_selected();
            b.filter_dict_eq(0, "error", &mut sel);
            cnt += sel.count_ones();
        })
        .unwrap();
        cnt
    });
    assert_eq!(e3_got, e3_expected);
    println!(
        "[E3] Syntax Immunity ({e3_objs} pretty objs, \\u006fr + shadow keys): {:6.2} ms (exact hits={e3_got})\n",
        e3_s * 1000.0
    );

    // -----------------------------------------------------------------------
    // E4 — Single Giant JSON Document (~50 MB) + Subtree Vaulting
    // -----------------------------------------------------------------------
    let mut giant = String::from("{\"id\":424242,\"status\":\"error\",\"big_payload\":[");
    for i in 0..500_000 {
        if i > 0 {
            giant.push(',');
        }
        let _ = write!(
            giant,
            "{{\"seq\":{i},\"msg\":\"padding-payload-entry-{i:06}-xxxxxxxxxxxxxxxxxxxx\"}}"
        );
    }
    giant.push_str("],\"metrics\":{\"latency_us\":9777}}");
    let giant_mb = giant.len() as f64 / 1e6;

    let e4_plan = ProjectionPlan::compile(&[
        ColSpec {
            pointer: "/id",
            kind: ColKind::U64,
        },
        ColSpec {
            pointer: "/status",
            kind: ColKind::DictStr,
        },
        ColSpec {
            pointer: "/metrics/latency_us",
            kind: ColKind::I64,
        },
    ])
    .unwrap();
    let (e4_tape_s, e4_tape_id) = best_of(3, || {
        let mut sc = ParserScratch::with_capacity(giant.len());
        let mut tp = Tape::with_capacity(1024, 1024);
        parse_tape_into(&giant, &mut sc, &mut tp).unwrap();
        tp.root().get("id").and_then(|v| v.as_u64()).unwrap()
    });
    let (e4_ven_s, e4_ven_id) = best_of(3, || {
        let mut sc = ParserScratch::with_capacity(giant.len());
        let mut batch = ColumnBatch::with_capacity(&e4_plan, 1);
        project_document_with_config(&giant, &e4_plan, cfg, &mut sc, &mut batch).unwrap();
        batch.u64_slice(0).unwrap()[0]
    });
    assert_eq!(e4_ven_id, e4_tape_id);
    println!("[E4] Single Giant Document ({giant_mb:.2} MB)");
    println!(
        "   Tape full parse:         {:6.2} ms ({:5.2} GB/s)",
        e4_tape_s * 1000.0,
        (giant.len() as f64 / 1e9) / e4_tape_s
    );
    println!(
        "   Venturi Subtree Vaulting:{:6.2} ms ({:5.2} GB/s, {:.2}x vs Tape)\n",
        e4_ven_s * 1000.0,
        (giant.len() as f64 / 1e9) / e4_ven_s,
        e4_tape_s / e4_ven_s
    );

    // -----------------------------------------------------------------------
    // E5 — Lazy Cracking Q* on Raw NDJSON
    // -----------------------------------------------------------------------
    let raw_bytes_len = ndjson.len();
    let mut lazy_store = VenturiStore::open_lazy(ndjson.into_bytes());

    let p_q1 = ProjectionPlan::compile(&[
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
    let (crack1_s, cracked1) = best_of(1, || lazy_store.crack_columns(&p_q1).unwrap());
    let (lazy_q1_s, (l_ids1, _)) = best_of(5, || {
        lazy_store
            .query_lazy()
            .ablate_zonemap(ablate_zonemap)
            .where_dict_eq("/status", "error")
            .collect_u64("/id")
            .unwrap()
    });
    assert_eq!(l_ids1.len(), exp_err_count);
    println!(
        "[E5] Lazy Cracking on {records} docs ({:.2} MB raw)",
        raw_bytes_len as f64 / 1e6
    );
    println!(
        "   Crack 2 cols (/status, /id): {:6.2} ms ({cracked1} blobs) | query_lazy(): {:6.2} ms\n",
        crack1_s * 1000.0,
        lazy_q1_s * 1000.0
    );

    // -----------------------------------------------------------------------
    // E6 — Append-Only Hot Tail Consistency
    // -----------------------------------------------------------------------
    let (append_s, _) = best_of(1, || {
        store
            .append_ndjson(
                "{\"id\":888001,\"ts\":1700500001,\"service\":\"edge\",\"status\":\"error\",\"code\":503,\"latency_us\":9100,\"region\":\"eu-west-1\"}\n\
                 {\"id\":888002,\"ts\":1700500002,\"service\":\"edge\",\"status\":\"ok\",\"code\":200,\"latency_us\":150,\"region\":\"us-east-1\"}\n",
            )
            .unwrap()
    });
    let (e6_q_s, (e6_ids, e6_stats)) = best_of(5, || {
        store
            .query()
            .ablate_zonemap(ablate_zonemap)
            .where_dict_eq("/status", "error")
            .collect_u64("/id")
            .unwrap()
    });
    assert_eq!(e6_ids.len(), exp_err_count + 1);
    assert_eq!(e6_stats.hot_tail_rows, 2);
    println!(
        "[E6] Hot Tail Append: append {:6.3} ms | hybrid query (stripes + hot tail): {:6.2} ms | matched={} (hot_tail_rows={})",
        append_s * 1000.0,
        e6_q_s * 1000.0,
        e6_ids.len(),
        e6_stats.hot_tail_rows
    );
}
