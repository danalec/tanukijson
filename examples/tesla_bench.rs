// SPDX-License-Identifier: AGPL-3.0-only

//! Tesla Valve NDJSON + In-Memory Pack Store benchmark (`NibblePrefilter`,
//! `JsonMask` row-pattern nibble cover + post-mask `line_cut` + `decides`,
//! `JsonSig512` n-gram pruning, 64 KiB page blocks, and clustered `.tvj` packs).
//!
//! Supports paper-style runtime ablations with strict parity gating:
//! - `TANUKIJSON_ABLATE_NGRAM=1`: disables n-gram pruning in pack queries
//! - `TANUKIJSON_ABLATE_MASK=1`: disables `JsonMask` in block queries (falls back to full line scan)
//! - `TANUKIJSON_ABLATE_CLUSTER=1`: disables clustering in `.tvj` ingestion
//!
//! ```text
//! cargo run --release --example tesla_bench
//! ```

use std::fmt::Write as _;
use std::time::Instant;

use tanukijson::ondemand::{KeyChoker, Ondemand};
use tanukijson::tesla::{
    ByteClass, DEFAULT_BLOCK_BYTES, JsonMask, Manifest, MaskBranch, NibblePrefilter, PackBuilder,
    build_query512, extract_u64_after_key, scan_ndjson_lazy, scan_ndjson_mask_count,
    scan_ndjson_mask_slice, scan_ndjson_slice, scan_ndjson_tape,
};
use tanukijson::{ParserScratch, Tape, for_each_ndjson_tape_batch};

struct CorpusMeta {
    ndjson: String,
    uniform_err: usize,
    burst_sev1: usize,
    lat89xx_or_alert: usize,
    tv_or_alert: usize,
}

fn build_corpus(records: usize) -> CorpusMeta {
    let mut out = String::with_capacity(records * 155);
    let mut uniform_err = 0usize;
    let mut burst_sev1 = 0usize;
    let mut lat89xx_or_alert = 0usize;
    let mut tv_or_alert = 0usize;
    for i in 0..records {
        // ~0.5% uniform selective error records ("diodic needle").
        let is_err = i % 200 == 42;
        let status = if is_err {
            uniform_err += 1;
            "error"
        } else {
            "ok"
        };
        // Clustered 2,000-doc incident burst (0.5% contiguous window).
        let is_burst = (180_000..182_000).contains(&i);
        let incident = if is_burst {
            burst_sev1 += 1;
            "sev1-nvme"
        } else {
            "none"
        };
        let latency = (i * 37) % 9000;
        if is_err || is_burst || (8900..=8999).contains(&latency) {
            lat89xx_or_alert += 1;
        }
        let is_eu = i % 333 == 5;
        let region = if is_eu { "eu-west-1" } else { "us-east-1" };
        if is_err || is_burst || is_eu {
            tv_or_alert += 1;
        }
        let _ = writeln!(
            out,
            "{{\"id\":{i},\"ts\":{},\"service\":\"auth-gateway-{}\",\"status\":\"{status}\",\"incident\":\"{incident}\",\"latency_us\":{latency},\"region\":\"{region}\"}}",
            1_700_000_000u64 + i as u64,
            i % 16,
        );
    }
    CorpusMeta {
        ndjson: out,
        uniform_err,
        burst_sev1,
        lat89xx_or_alert,
        tv_or_alert,
    }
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

fn env_flag(name: &str) -> bool {
    std::env::var(name).map(|v| v == "1").unwrap_or(false)
}

fn main() {
    let ablate_ngram = env_flag("TANUKIJSON_ABLATE_NGRAM");
    let ablate_mask = env_flag("TANUKIJSON_ABLATE_MASK");
    let ablate_cluster = env_flag("TANUKIJSON_ABLATE_CLUSTER");

    let records = 400_000usize;
    let corpus = build_corpus(records);
    let ndjson = &corpus.ndjson;
    let bytes = ndjson.len();
    println!(
        "== Tesla Valve NDJSON & Pack Benchmark ({records} docs, {:.2} MB, std) ==",
        bytes as f64 / 1e6
    );
    println!(
        "   gates: uniform={}, burst={}, alt+class={}; ablations: ngram={ablate_ngram} mask={ablate_mask} cluster={ablate_cluster}",
        corpus.uniform_err, corpus.burst_sev1, corpus.lat89xx_or_alert
    );

    // 1. Full Tape & Lazy NDJSON parse.
    let (s1_secs, c1) = best_of(3, || {
        let mut scratch = ParserScratch::with_capacity(256 * 1024);
        let mut tape = Tape::with_capacity(64, 256);
        let mut count = 0usize;
        for_each_ndjson_tape_batch(ndjson, &mut scratch, &mut tape, |_| {
            count += 1;
        })
        .unwrap();
        count
    });
    assert_eq!(c1, records);
    println!(
        "1T NDJSON Tape full parse:          {:7.2} ms  {:6.2} GB/s",
        s1_secs * 1000.0,
        (bytes as f64 / 1e9) / s1_secs
    );

    let (mt_secs, mt_res) = best_of(5, || {
        scan_ndjson_tape(ndjson, |tape| {
            tape.root().get("id").and_then(|v| v.as_u64())
        })
        .unwrap()
    });
    assert_eq!(mt_res.len(), records);
    println!(
        "1T Scan NDJSON Tape parse:          {:7.2} ms  {:6.2} GB/s",
        mt_secs * 1000.0,
        (bytes as f64 / 1e9) / mt_secs
    );

    let id_choker = KeyChoker::new(&["id"]);
    let (lazy_mt_secs, lazy_mt_res) = best_of(5, || {
        scan_ndjson_lazy(ndjson, |doc| {
            let mut id = None;
            doc.object_entries_choked(&id_choker, |_, _, v| {
                id = v.as_u64()?;
                Ok(false)
            })?;
            Ok(id)
        })
        .unwrap()
    });
    assert_eq!(lazy_mt_res.len(), records);
    println!(
        "1T Scan NDJSON Lazy (OnDemand):     {:6.2} ms  {:6.2} GB/s",
        lazy_mt_secs * 1000.0,
        (bytes as f64 / 1e9) / lazy_mt_secs
    );

    // 2. Line-first NibblePrefilter vs Mask-first JsonMask (with post-mask `line_cut`) vs `decides`.
    let pf = NibblePrefilter::new(br#""status":"error""#).unwrap();
    let (dio_secs, dio_ids) = best_of(7, || {
        scan_ndjson_slice(ndjson, Some(&pf), |line, scratch| {
            let mut od = Ondemand::from_scratch(line, scratch).ok()?;
            let mut id = None;
            let _ = od
                .root_lazy()
                .ok()?
                .object_entries_choked(&id_choker, |_, _, v| {
                    id = v.as_u64()?;
                    Ok(false)
                });
            od.into_scratch(scratch);
            id
        })
    });
    assert_eq!(dio_ids.len(), corpus.uniform_err);
    println!(
        "1T NibblePrefilter (line-first):    {:7.2} ms  {:6.2} GB/s  (Di = {:.1}x, hits = {})",
        dio_secs * 1000.0,
        (bytes as f64 / 1e9) / dio_secs,
        records as f64 / dio_ids.len() as f64,
        dio_ids.len()
    );

    let mask_err = JsonMask::literal(br#""status":"error""#).unwrap();
    let (mf_choker_secs, mf_choker_ids) = best_of(7, || {
        scan_ndjson_mask_slice(ndjson, &mask_err, |line, _, scratch| {
            let mut od = Ondemand::from_scratch(line, scratch).ok()?;
            let mut id = None;
            let _ = od
                .root_lazy()
                .ok()?
                .object_entries_choked(&id_choker, |_, _, v| {
                    id = v.as_u64()?;
                    Ok(false)
                });
            od.into_scratch(scratch);
            id
        })
    });
    assert_eq!(mf_choker_ids, dio_ids);
    println!(
        "1T JsonMask (mask-first) + Choker:  {:7.2} ms  {:6.2} GB/s  (hits = {})",
        mf_choker_secs * 1000.0,
        (bytes as f64 / 1e9) / mf_choker_secs,
        mf_choker_ids.len()
    );

    let (mf_anch_secs, mf_anch_ids) = best_of(7, || {
        scan_ndjson_mask_slice(ndjson, &mask_err, |line, _, _| {
            extract_u64_after_key(line.as_bytes(), br#""id":"#)
        })
    });
    assert_eq!(mf_anch_ids, dio_ids);
    println!(
        "1T JsonMask + anchored id:          {:7.2} ms  {:6.2} GB/s  (hits = {})",
        mf_anch_secs * 1000.0,
        (bytes as f64 / 1e9) / mf_anch_secs,
        mf_anch_ids.len()
    );

    let (decides_secs, decided_cnt) = best_of(7, || scan_ndjson_mask_count(ndjson, &mask_err));
    assert_eq!(decided_cnt, corpus.uniform_err);
    println!(
        "1T JsonMask decides (count only):   {:7.2} ms  {:6.2} GB/s  (hits = {})",
        decides_secs * 1000.0,
        (bytes as f64 / 1e9) / decides_secs,
        decided_cnt
    );

    // Multi-branch alternation + numeric class:
    // `"status":"error" | "incident":"sev1-nvme" | "latency_us":89[0-9][0-9](,|})`
    let b_err = MaskBranch::literal(br#""status":"error""#).unwrap();
    let b_sev = MaskBranch::literal(br#""incident":"sev1-nvme""#).unwrap();
    let mut b_lat_terms: Vec<ByteClass> =
        br#""latency_us":89"#.iter().map(|&b| ByteClass::byte(b)).collect();
    b_lat_terms.push(ByteClass::ascii_digit());
    b_lat_terms.push(ByteClass::ascii_digit());
    b_lat_terms.push(ByteClass::from_bytes(b",}"));
    let b_lat = MaskBranch::from_classes(&b_lat_terms).unwrap();
    let mask_alt = JsonMask::from_branches(vec![b_err, b_sev, b_lat], true).unwrap();

    let (alt_secs, alt_cnt) = best_of(7, || scan_ndjson_mask_count(ndjson, &mask_alt));
    assert_eq!(alt_cnt, corpus.lat89xx_or_alert);
    println!(
        "1T JsonMask alt+class decides:      {:7.2} ms  {:6.2} GB/s  (hits = {})",
        alt_secs * 1000.0,
        (bytes as f64 / 1e9) / alt_secs,
        alt_cnt
    );

    // 3. .tvj Pack Store Evolution: Per-Doc vs 64 KiB Block vs Clustered 64 KiB Block.
    // 3a. Baseline per-doc store
    let t_b0 = Instant::now();
    let perdoc_store = {
        let mut pb = PackBuilder::new();
        pb.add_ndjson(ndjson.as_bytes());
        pb.finish()
    };
    let build_perdoc_ms = t_b0.elapsed().as_secs_f64() * 1000.0;
    let m_perdoc_raw = perdoc_store.encode_manifest();
    let t_d0 = Instant::now();
    let m_perdoc = Manifest::decode(&m_perdoc_raw).unwrap();
    let decode_perdoc_ms = t_d0.elapsed().as_secs_f64() * 1000.0;

    // 3b. 64 KiB Page-Block store
    let t_b1 = Instant::now();
    let block_store = {
        let mut pb = PackBuilder::new();
        pb.add_ndjson_blocks(ndjson.as_bytes(), DEFAULT_BLOCK_BYTES);
        pb.finish()
    };
    let build_block_ms = t_b1.elapsed().as_secs_f64() * 1000.0;
    let m_block_raw = block_store.encode_manifest();
    let t_d1 = Instant::now();
    let m_block = Manifest::decode(&m_block_raw).unwrap();
    let decode_block_ms = t_d1.elapsed().as_secs_f64() * 1000.0;

    let b_err_tv = MaskBranch::literal(br#""status":"error""#).unwrap();
    let b_sev_tv = MaskBranch::literal(br#""incident":"sev1-nvme""#).unwrap();
    let mut b_reg_terms: Vec<ByteClass> =
        br#""region":"eu-west-"#.iter().map(|&b| ByteClass::byte(b)).collect();
    b_reg_terms.push(ByteClass::ascii_digit());
    b_reg_terms.push(ByteClass::byte(b'"'));
    let b_reg_tv = MaskBranch::from_classes(&b_reg_terms).unwrap();
    let mask_tv_or = JsonMask::from_branches(vec![b_err_tv, b_sev_tv, b_reg_tv], true).unwrap();

    // 3c. Clustered 64 KiB Page-Block store (routed by alt+class matches)
    let t_b2 = Instant::now();
    let clust_store = {
        let mut pb = PackBuilder::new();
        if ablate_cluster {
            pb.add_ndjson_blocks(ndjson.as_bytes(), DEFAULT_BLOCK_BYTES);
        } else {
            pb.add_ndjson_clustered(ndjson.as_bytes(), DEFAULT_BLOCK_BYTES, |line| {
                if pf.matches(line) {
                    2u8
                } else if mask_tv_or.matches(line) {
                    1u8
                } else {
                    0u8
                }
            });
        }
        pb.finish()
    };
    let build_clust_ms = t_b2.elapsed().as_secs_f64() * 1000.0;

    println!(
        "\n-- Manifest Scaling: per-doc {:.2} MB ({} docs, decode {:.2} ms, build {:.1} ms) -> block {:.1} KB ({} blocks, decode {:.3} ms, build {:.1} ms) --",
        m_perdoc_raw.len() as f64 / 1e6,
        m_perdoc.docs_meta.len(),
        decode_perdoc_ms,
        build_perdoc_ms,
        m_block_raw.len() as f64 / 1e3,
        m_block.docs_meta.len(),
        decode_block_ms,
        build_block_ms,
    );
    println!(
        "   clustered block build: {:.1} ms ({} blocks)",
        build_clust_ms,
        clust_store.manifest().docs_meta.len()
    );

    let extract_choked =
        |line: &str, _loc: &tanukijson::tesla::DocMeta, scratch: &mut ParserScratch| {
            let mut od = Ondemand::from_scratch(line, scratch).ok()?;
            let mut id = None;
            let _ = od
                .root_lazy()
                .ok()?
                .object_entries_choked(&id_choker, |_, _, v| {
                    id = v.as_u64()?;
                    Ok(false)
                });
            od.into_scratch(scratch);
            id
        };

    let q_sig_uniform_owned = build_query512(r#""status":"error""#).unwrap();
    let q_sig_burst_owned = build_query512(r#""incident":"sev1-nvme""#).unwrap();
    let q_sig_uniform = (!ablate_ngram).then_some(&q_sig_uniform_owned);
    let q_sig_burst = (!ablate_ngram).then_some(&q_sig_burst_owned);
    let blk_mask = (!ablate_mask).then_some(&mask_err);
    let pf_burst = NibblePrefilter::new(br#""incident":"sev1-nvme""#).unwrap();

    let (perdoc_u_secs, (perdoc_u_ids, perdoc_u_stats)) = best_of(5, || {
        perdoc_store
            .query(q_sig_uniform, Some(&pf), extract_choked)
            .unwrap()
    });
    assert_eq!(perdoc_u_ids.len(), corpus.uniform_err);

    let (perdoc_b_secs, (perdoc_b_ids, perdoc_b_stats)) = best_of(7, || {
        perdoc_store
            .query(q_sig_burst, Some(&pf_burst), extract_choked)
            .unwrap()
    });
    assert_eq!(perdoc_b_ids.len(), corpus.burst_sev1);

    let (blk_u_secs, (mut blk_u_ids, blk_u_stats)) = best_of(7, || {
        block_store
            .block_query(q_sig_uniform, blk_mask, |line, _, _, _| {
                if !pf.matches(line.as_bytes()) {
                    return None;
                }
                extract_u64_after_key(line.as_bytes(), br#""id":"#)
            })
            .unwrap()
    });
    blk_u_ids.sort_unstable();
    assert_eq!(blk_u_ids.len(), corpus.uniform_err);

    let (clust_u_secs, (mut clust_u_ids, clust_u_stats)) = best_of(7, || {
        clust_store
            .block_query(q_sig_uniform, blk_mask, |line, _, _, _| {
                if !pf.matches(line.as_bytes()) {
                    return None;
                }
                extract_u64_after_key(line.as_bytes(), br#""id":"#)
            })
            .unwrap()
    });
    clust_u_ids.sort_unstable();
    assert_eq!(clust_u_ids, blk_u_ids);

    let alt_sigs_owned = mask_tv_or.to_query_sigs512().unwrap();
    let alt_sigs: &[tanukijson::tesla::JsonSig512] =
        if ablate_ngram { &[] } else { &alt_sigs_owned };
    let (clust_alt_secs, (mut clust_alt_ids, clust_alt_stats)) = best_of(7, || {
        clust_store
            .block_query_any(
                alt_sigs,
                (!ablate_mask).then_some(&mask_tv_or),
                |line, _, _, _| extract_u64_after_key(line.as_bytes(), br#""id":"#),
            )
            .unwrap()
    });
    clust_alt_ids.sort_unstable();
    assert_eq!(clust_alt_ids.len(), corpus.tv_or_alert);

    println!(
        "1T PerDoc Pruned (uniform 1/200):   {:7.2} ms  {:6.2} GB/s  (pruned {}/{}, read {:.2} MB, hits = {})",
        perdoc_u_secs * 1000.0,
        (bytes as f64 / 1e9) / perdoc_u_secs,
        perdoc_u_stats.pruned_docs,
        perdoc_u_stats.total_docs,
        perdoc_u_stats.bytes_read as f64 / 1e6,
        perdoc_u_ids.len(),
    );
    println!(
        "1T PerDoc Pruned (clustered burst): {:7.2} ms  {:6.2} GB/s  (pruned {}/{}, read {:.2} MB, hits = {})",
        perdoc_b_secs * 1000.0,
        (bytes as f64 / 1e9) / perdoc_b_secs,
        perdoc_b_stats.pruned_docs,
        perdoc_b_stats.total_docs,
        perdoc_b_stats.bytes_read as f64 / 1e6,
        perdoc_b_ids.len(),
    );
    println!(
        "1T Block-64K Query (uniform):       {:7.2} ms  {:6.2} GB/s  (pruned {}/{}, read {:.2} MB, hits = {})",
        blk_u_secs * 1000.0,
        (bytes as f64 / 1e9) / blk_u_secs,
        blk_u_stats.pruned_docs,
        blk_u_stats.total_docs,
        blk_u_stats.bytes_read as f64 / 1e6,
        blk_u_ids.len(),
    );
    println!(
        "1T Clustered-64K Query (uniform):   {:7.2} ms  {:6.2} GB/s  (pruned {}/{}, read {:.2} MB, hits = {})",
        clust_u_secs * 1000.0,
        (bytes as f64 / 1e9) / clust_u_secs,
        clust_u_stats.pruned_docs,
        clust_u_stats.total_docs,
        clust_u_stats.bytes_read as f64 / 1e6,
        clust_u_ids.len(),
    );
    println!(
        "1T Clustered-64K OR Query (alt):    {:7.2} ms  {:6.2} GB/s  (pruned {}/{}, read {:.2} MB, hits = {})",
        clust_alt_secs * 1000.0,
        (bytes as f64 / 1e9) / clust_alt_secs,
        clust_alt_stats.pruned_docs,
        clust_alt_stats.total_docs,
        clust_alt_stats.bytes_read as f64 / 1e6,
        clust_alt_ids.len(),
    );
}
