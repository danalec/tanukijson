use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::hint::black_box;
use std::path::Path;
use std::time::Instant;
use tanukijson::ondemand::for_each_ndjson_lazy_batch;
use tanukijson::tape::for_each_ndjson_tape_batch;
use tanukijson::tesla::store::{
    scan_ndjson_lazy_par, scan_ndjson_mask_slice_par, scan_ndjson_tape_par,
};
use tanukijson::tesla::{JsonMask, extract_i64_after_key, extract_u64_after_key};
use tanukijson::venturi::{
    ColKind, ColSpec, ProjectionPlan, ProjectorConfig, VenturiStore, project_ndjson_par,
};
use tanukijson::{
    FlatArena, KeyChoker, LazyOndemand, LazyValue, ParserScratch, SlimBitmasks, StringSpan, Tape,
    TokenOndemand, for_each_ndjson_token_batch, minify_into, parse_flat_into, parse_tape_into,
    scan_slim_bitmasks_into, scan_tokens_only_into,
};

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn bench_gbps<F: FnMut()>(bytes: usize, mut f: F) -> f64 {
    let target_batch_sec = 0.08f64;
    let trials = 7usize;
    f();
    let t0 = Instant::now();
    f();
    let one = t0.elapsed().as_secs_f64();
    let batch = if one > 1e-9 && one < target_batch_sec {
        ((target_batch_sec / one) as usize).clamp(1, 50_000)
    } else if one <= 1e-9 {
        1000
    } else {
        1
    };
    for _ in 0..batch.min(5) {
        f();
    }
    let mut gbps = Vec::with_capacity(trials);
    for _ in 0..trials {
        let s = Instant::now();
        for _ in 0..batch {
            f();
        }
        let dt = s.elapsed().as_secs_f64();
        gbps.push((bytes as f64 * batch as f64 / 1e9) / dt);
    }
    gbps.sort_by(|a, b| a.total_cmp(b));
    gbps[gbps.len() / 2]
}

struct Corpus {
    name: &'static str,
    raw: String,
}

const CANONICAL: [&str; 14] = [
    "apache_builds.json",
    "canada.json",
    "citm_catalog.json",
    "github_events.json",
    "gsoc-2018.json",
    "instruments.json",
    "marine_ik.json",
    "mesh.json",
    "mesh.pretty.json",
    "numbers.json",
    "random.json",
    "twitter.json",
    "twitterescaped.json",
    "update-center.json",
];

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: {} <simdjson-data/jsonexamples> <simdjson/jsonexamples>", args[0]);
        std::process::exit(1);
    }
    let data_dir = Path::new(&args[1]);
    let ex_dir = Path::new(&args[2]);

    println!(
        "TANUKI_ARCH|avx512={}|avx2={}|threads={}",
        tanukijson::has_avx512_json(),
        tanukijson::has_avx2(),
        tanukijson::effective_threads()
    );

    let corpora: Vec<Corpus> = CANONICAL
        .iter()
        .map(|&name| Corpus {
            name,
            raw: std::fs::read_to_string(data_dir.join(name)).expect("read corpus"),
        })
        .collect();

    println!("\n[SUITE 1-3] 14 Corpora (Stage1 Tokens/Slim, Tape DOM, FlatArena DOM, Minify, Serialize)");
    let (mut gm_s1_tok, mut gm_s1_slim, mut gm_tape, mut gm_flat, mut gm_min, mut gm_ser) =
        (1.0f64, 1.0f64, 1.0f64, 1.0f64, 1.0f64, 1.0f64);

    let mut scratch = ParserScratch::with_capacity(4 * 1024 * 1024);
    let mut cidx = tanukijson::json_scan::CompactIndex::default();
    let mut slim = SlimBitmasks::new();
    let mut tape = Tape::with_capacity(64 * 1024, 256 * 1024);
    let mut flat = FlatArena::new();
    let mut min_out = Vec::with_capacity(4 * 1024 * 1024);
    let mut ser_out = Vec::with_capacity(4 * 1024 * 1024);

    for c in &corpora {
        let n = c.raw.len();
        let b = c.raw.as_bytes();

        let g_s1_tok = bench_gbps(n, || {
            scan_tokens_only_into(b, &mut cidx);
            black_box(cidx.tokens.len());
        });
        let g_s1_slim = bench_gbps(n, || {
            scan_slim_bitmasks_into(b, &mut slim);
            black_box(slim.num_blocks);
        });
        let g_tape = bench_gbps(n, || {
            parse_tape_into(&c.raw, &mut scratch, &mut tape).unwrap();
            black_box(tape.len());
        });
        let g_flat = bench_gbps(n, || {
            parse_flat_into(&c.raw, &mut scratch, &mut flat).unwrap();
            black_box(flat.root().is_object());
        });
        let g_min = bench_gbps(n, || {
            minify_into(&c.raw, &mut min_out).unwrap();
            black_box(min_out.len());
        });
        let min_len = min_out.len();

        parse_tape_into(&c.raw, &mut scratch, &mut tape).unwrap();
        let g_ser = bench_gbps(n, || {
            ser_out.clear();
            tape.root().to_json_into(&mut ser_out);
            black_box(ser_out.len());
        });
        let ser_len = ser_out.len();

        gm_s1_tok *= g_s1_tok;
        gm_s1_slim *= g_s1_slim;
        gm_tape *= g_tape;
        gm_flat *= g_flat;
        gm_min *= g_min;
        gm_ser *= g_ser;

        println!(
            "CORPUS|{:<20}|bytes={:8}|min_len={:8}|ser_len={:8}|s1_tok={:6.2}|s1_slim={:6.2}|tape={:6.2}|flat={:6.2}|min={:6.2}|ser={:6.2}",
            c.name, n, min_len, ser_len, g_s1_tok, g_s1_slim, g_tape, g_flat, g_min, g_ser
        );
    }
    let p = 1.0 / (corpora.len() as f64);
    println!(
        "GEOMEAN|14_CORPORA|s1_tok={:6.2}|s1_slim={:6.2}|tape={:6.2}|flat={:6.2}|min={:6.2}|ser={:6.2}",
        gm_s1_tok.powf(p),
        gm_s1_slim.powf(p),
        gm_tape.powf(p),
        gm_flat.powf(p),
        gm_min.powf(p),
        gm_ser.powf(p)
    );

    let find_c = |nm: &str| &corpora.iter().find(|c| c.name == nm).unwrap().raw;
    let tw = find_c("twitter.json");
    let can = find_c("canada.json");
    let citm = find_c("citm_catalog.json");

    println!("\n[SUITE 4] Canonical On-Demand / Query Benchmarks");
    let mut od_sc = ParserScratch::with_capacity(tw.len().max(can.len()).max(citm.len()));

    // 4.1 distinct_user_id
    let ch_duid_root = KeyChoker::new(&["statuses"]);
    let ch_duid_tw = KeyChoker::new(&["user", "retweeted_status"]);
    let ch_user = KeyChoker::new(&["user"]);
    let ch_id = KeyChoker::new(&["id"]);
    let mut uids = Vec::with_capacity(256);
    let mut run_duid_lazy = || {
        uids.clear();
        let mut od = LazyOndemand::from_scratch(tw, &mut od_sc).unwrap();
        od.root()
            .unwrap()
            .object_entries_choked(&ch_duid_root, |_, _, st| {
                st.array_items(|_, t| {
                    t.object_entries_choked(&ch_duid_tw, |slot, _, child| {
                        if slot == 0 {
                            child.object_entries_choked(&ch_id, |_, _, v| {
                                if let Some(id) = v.as_u64()? {
                                    uids.push(id);
                                }
                                Ok(false)
                            })?;
                        } else {
                            child.object_entries_choked(&ch_user, |_, _, u| {
                                u.object_entries_choked(&ch_id, |_, _, v| {
                                    if let Some(id) = v.as_u64()? {
                                        uids.push(id);
                                    }
                                    Ok(false)
                                })?;
                                Ok(false)
                            })?;
                        }
                        Ok(true)
                    })?;
                    Ok(true)
                })?;
                Ok(false)
            })
            .unwrap();
        od.into_scratch(&mut od_sc);
        black_box(uids.len());
    };
    run_duid_lazy();
    let g_duid_lazy = bench_gbps(tw.len(), || run_duid_lazy());
    drop(run_duid_lazy);
    let uid_raw = uids.len();
    let uid_distinct: HashSet<u64> = uids.iter().copied().collect();
    let mut tok_uid_raw = 0usize;
    let g_duid_tok = bench_gbps(tw.len(), || {
        uids.clear();
        TokenOndemand::with_scratch(tw, &mut od_sc, |od| {
            let mut root = od.root()?.object()?;
            let mut sts = root.find_field("statuses")?.array()?;
            while let Some(mut t) = sts.next_object()? {
                if let Some(id) = t.find_field("user")?.object()?.find_field("id")?.as_u64()? {
                    uids.push(id);
                }
                if let Some(rt) = t.try_find_field("retweeted_status")?
                    && let Some(u) = rt.object()?.try_find_field("user")?
                    && let Some(id) = u.object()?.find_field("id")?.as_u64()?
                {
                    uids.push(id);
                }
            }
            Ok(())
        })
        .unwrap();
        tok_uid_raw = uids.len();
        black_box(tok_uid_raw);
    });
    assert_eq!(tok_uid_raw, uid_raw);
    let g_duid_tape = bench_gbps(tw.len(), || {
        uids.clear();
        parse_tape_into(tw, &mut scratch, &mut tape).unwrap();
        if let Some(arr) = tape.root().get("statuses") {
            for t in arr.array_iter() {
                if let Some(id) = t.get("user").and_then(|u| u.get("id")).and_then(|v| v.as_u64()) {
                    uids.push(id);
                }
                if let Some(id) = t
                    .get("retweeted_status")
                    .and_then(|r| r.get("user"))
                    .and_then(|u| u.get("id"))
                    .and_then(|v| v.as_u64())
                {
                    uids.push(id);
                }
            }
        }
        black_box(uids.len());
    });
    println!(
        "Q4|distinct_user_id|count={}|raw={}|lazy={:6.2}|tok={:6.2}|tape={:6.2}",
        uid_distinct.len(),
        uid_raw,
        g_duid_lazy,
        g_duid_tok,
        g_duid_tape
    );

    // 4.2 top_tweet (max_retweet_count = 60)
    let ch_top = KeyChoker::new(&["text", "user", "retweet_count"]);
    let ch_sn = KeyChoker::new(&["screen_name"]);
    let (mut best_rt, mut best_sn, mut best_txt) = (-1i64, String::new(), String::new());
    let g_top_lazy = bench_gbps(tw.len(), || {
        best_rt = -1;
        let mut od = LazyOndemand::from_scratch(tw, &mut od_sc).unwrap();
        od.root()
            .unwrap()
            .object_entries_choked(&ch_duid_root, |_, _, st| {
                st.array_items(|_, t| {
                    let (mut txt, mut sn, mut rtc) = (None, None, -1i64);
                    t.object_entries_choked(&ch_top, |slot, _, v| {
                        match slot {
                            0 => txt = v.as_str()?,
                            1 => {
                                v.object_entries_choked(&ch_sn, |_, _, sv| {
                                    sn = sv.as_str()?;
                                    Ok(false)
                                })?;
                            }
                            _ => {
                                if let Some(r) = v.as_i64()? {
                                    rtc = r;
                                }
                            }
                        }
                        Ok(true)
                    })?;
                    if rtc <= 60 && rtc >= best_rt {
                        best_rt = rtc;
                        if let Some(s) = sn {
                            best_sn = s.into_owned();
                        }
                        if let Some(s) = txt {
                            best_txt = s.into_owned();
                        }
                    }
                    Ok(true)
                })?;
                Ok(true)
            })
            .unwrap();
        od.into_scratch(&mut od_sc);
        black_box(best_rt);
    });
    let mut sbuf = Vec::with_capacity(4096);
    let (mut tok_best_rt, mut tok_best_fnv) = (-1i64, 0u64);
    let g_top_tok = bench_gbps(tw.len(), || {
        let mut br = -1i64;
        let (mut bsn, mut btxt): (Option<StringSpan>, Option<StringSpan>) = (None, None);
        TokenOndemand::with_scratch(tw, &mut od_sc, |od| {
            let mut root = od.root()?.object()?;
            let mut sts = root.find_field("statuses")?.array()?;
            while let Some(mut t) = sts.next_object()? {
                let txt = t.find_field("text")?.raw_string_span()?;
                let sn = t.find_field("user")?.object()?.find_field("screen_name")?.raw_string_span()?;
                if let Some(rtc) = t.find_field("retweet_count")?.as_i64()?
                    && rtc <= 60
                    && rtc >= br
                {
                    br = rtc;
                    bsn = sn;
                    btxt = txt;
                }
            }
            drop(sts);
            drop(root);
            if let Some(sp) = bsn {
                let _ = od.decode_string_span(sp, &mut sbuf)?;
            }
            if let Some(sp) = btxt {
                tok_best_fnv = fnv1a(od.decode_string_span(sp, &mut sbuf)?.as_bytes());
            }
            Ok(())
        })
        .unwrap();
        tok_best_rt = br;
        black_box((tok_best_rt, tok_best_fnv));
    });
    assert_eq!(tok_best_rt, best_rt);
    assert_eq!(tok_best_fnv, fnv1a(best_txt.as_bytes()));
    let g_top_tape = bench_gbps(tw.len(), || {
        let mut br = -1i64;
        let (mut bsn, mut btxt) = ("", "");
        parse_tape_into(tw, &mut scratch, &mut tape).unwrap();
        if let Some(arr) = tape.root().get("statuses") {
            for t in arr.array_iter() {
                if let Some(rtc) = t.get("retweet_count").and_then(|v| v.as_i64())
                    && rtc <= 60
                    && rtc >= br
                {
                    br = rtc;
                    bsn = t.get("user").and_then(|u| u.get("screen_name")).and_then(|v| v.as_str()).unwrap_or("");
                    btxt = t.get("text").and_then(|v| v.as_str()).unwrap_or("");
                }
            }
        }
        black_box((br, bsn.len() + btxt.len()));
    });
    println!(
        "Q4|top_tweet|rt={}|sn={}|txt_fnv={}|lazy={:6.2}|tok={:6.2}|tape={:6.2}",
        best_rt,
        best_sn,
        fnv1a(best_txt.as_bytes()),
        g_top_lazy,
        g_top_tok,
        g_top_tape
    );

    // 4.3 find_tweet (id = 505874901689851904)
    let ch_find = KeyChoker::new(&["id", "text"]);
    let mut found_txt = String::new();
    let g_find_lazy = bench_gbps(tw.len(), || {
        let mut od = LazyOndemand::from_scratch(tw, &mut od_sc).unwrap();
        od.root()
            .unwrap()
            .object_entries_choked(&ch_duid_root, |_, _, st| {
                st.array_items(|_, t| {
                    let (mut match_id, mut txt) = (false, None);
                    t.object_entries_choked(&ch_find, |slot, _, v| {
                        if slot == 0 {
                            match_id = v.as_u64()? == Some(505874901689851904);
                            if !match_id {
                                return Ok(false);
                            }
                        } else {
                            txt = v.as_str()?.map(|s| s.into_owned());
                        }
                        Ok(true)
                    })?;
                    if match_id {
                        if let Some(s) = txt {
                            found_txt = s;
                        }
                        return Ok(false);
                    }
                    Ok(true)
                })?;
                Ok(false)
            })
            .unwrap();
        od.into_scratch(&mut od_sc);
        black_box(found_txt.len());
    });
    let mut tok_find_fnv = 0u64;
    let g_find_tok = bench_gbps(tw.len(), || {
        TokenOndemand::with_scratch(tw, &mut od_sc, |od| {
            let mut root = od.root()?.object()?;
            let mut sts = root.find_field("statuses")?.array()?;
            while let Some(mut t) = sts.next_object()? {
                if t.find_field("id")?.as_u64()? == Some(505874901689851904) {
                    if let Some(s) = t.find_field("text")?.as_str_in(&mut sbuf)? {
                        tok_find_fnv = fnv1a(s.as_bytes());
                    }
                    t.abandon();
                    break;
                }
            }
            sts.abandon();
            root.abandon();
            Ok(())
        })
        .unwrap();
        black_box(tok_find_fnv);
    });
    assert_eq!(tok_find_fnv, fnv1a(found_txt.as_bytes()));
    let g_find_tape = bench_gbps(tw.len(), || {
        parse_tape_into(tw, &mut scratch, &mut tape).unwrap();
        if let Some(arr) = tape.root().get("statuses") {
            for t in arr.array_iter() {
                if t.get("id").and_then(|v| v.as_u64()) == Some(505874901689851904) {
                    black_box(t.get("text").and_then(|v| v.as_str()).map(str::len));
                    break;
                }
            }
        }
    });
    println!(
        "Q4|find_tweet|txt_fnv={}|lazy={:6.2}|tok={:6.2}|tape={:6.2}",
        fnv1a(found_txt.as_bytes()),
        g_find_lazy,
        g_find_tok,
        g_find_tape
    );

    // 4.4 partial_tweets
    let ch_pt = KeyChoker::new(&[
        "created_at",
        "id",
        "text",
        "in_reply_to_status_id",
        "user",
        "retweet_count",
        "favorite_count",
    ]);
    let ch_pt_u = KeyChoker::new(&["id", "screen_name"]);
    let (mut pt_cnt, mut pt_chk) = (0usize, 0u64);
    let g_pt_lazy = bench_gbps(tw.len(), || {
        let (mut cnt, mut acc) = (0usize, 0u64);
        let mut od = LazyOndemand::from_scratch(tw, &mut od_sc).unwrap();
        od.root()
            .unwrap()
            .object_entries_choked(&ch_duid_root, |_, _, st| {
                st.array_items(|_, t| {
                    t.object_entries_choked(&ch_pt, |slot, _, v| {
                        match slot {
                            0 | 2 => acc = acc.wrapping_add(v.as_str()?.map_or(0, |s| s.len() as u64)),
                            1 | 5 | 6 => acc = acc.wrapping_add(v.as_u64()?.unwrap_or(0)),
                            3 => acc = acc.wrapping_add(v.as_u64()?.unwrap_or(0)),
                            _ => {
                                v.object_entries_choked(&ch_pt_u, |us, _, uv| {
                                    if us == 0 {
                                        acc = acc.wrapping_add(uv.as_u64()?.unwrap_or(0));
                                    } else {
                                        acc = acc.wrapping_add(uv.as_str()?.map_or(0, |s| s.len() as u64));
                                    }
                                    Ok(true)
                                })?;
                            }
                        }
                        Ok(true)
                    })?;
                    cnt += 1;
                    Ok(true)
                })?;
                Ok(true)
            })
            .unwrap();
        od.into_scratch(&mut od_sc);
        pt_cnt = cnt;
        pt_chk = acc;
        black_box(acc);
    });
    let (mut tok_pt_cnt, mut tok_pt_chk) = (0usize, 0u64);
    let g_pt_tok = bench_gbps(tw.len(), || {
        let (mut cnt, mut acc) = (0usize, 0u64);
        TokenOndemand::with_scratch(tw, &mut od_sc, |od| {
            let mut root = od.root()?.object()?;
            let mut sts = root.find_field("statuses")?.array()?;
            while let Some(mut t) = sts.next_object()? {
                let ca = t.find_field("created_at")?.as_str_in(&mut sbuf)?.unwrap_or("");
                acc = acc.wrapping_add(ca.len() as u64);
                acc = acc.wrapping_add(t.find_field("id")?.as_u64()?.unwrap_or(0));
                let tx = t.find_field("text")?.as_str_in(&mut sbuf)?.unwrap_or("");
                acc = acc.wrapping_add(tx.len() as u64);
                acc = acc.wrapping_add(t.find_field("in_reply_to_status_id")?.as_u64()?.unwrap_or(0));
                let mut u = t.find_field("user")?.object()?;
                acc = acc.wrapping_add(u.find_field("id")?.as_u64()?.unwrap_or(0));
                let sn = u.find_field("screen_name")?.as_str_in(&mut sbuf)?.unwrap_or("");
                acc = acc.wrapping_add(sn.len() as u64);
                drop(u);
                acc = acc.wrapping_add(t.find_field("retweet_count")?.as_u64()?.unwrap_or(0));
                acc = acc.wrapping_add(t.find_field("favorite_count")?.as_u64()?.unwrap_or(0));
                cnt += 1;
            }
            Ok(())
        })
        .unwrap();
        tok_pt_cnt = cnt;
        tok_pt_chk = acc;
        black_box(acc);
    });
    assert_eq!((tok_pt_cnt, tok_pt_chk), (pt_cnt, pt_chk));
    let g_pt_tape = bench_gbps(tw.len(), || {
        let mut acc = 0u64;
        parse_tape_into(tw, &mut scratch, &mut tape).unwrap();
        if let Some(arr) = tape.root().get("statuses") {
            for t in arr.array_iter() {
                acc = acc
                    .wrapping_add(t.get("created_at").and_then(|v| v.as_str()).map_or(0, |s| s.len() as u64))
                    .wrapping_add(t.get("id").and_then(|v| v.as_u64()).unwrap_or(0))
                    .wrapping_add(t.get("text").and_then(|v| v.as_str()).map_or(0, |s| s.len() as u64))
                    .wrapping_add(t.get("in_reply_to_status_id").and_then(|v| v.as_u64()).unwrap_or(0))
                    .wrapping_add(t.get("retweet_count").and_then(|v| v.as_u64()).unwrap_or(0))
                    .wrapping_add(t.get("favorite_count").and_then(|v| v.as_u64()).unwrap_or(0));
                if let Some(u) = t.get("user") {
                    acc = acc
                        .wrapping_add(u.get("id").and_then(|v| v.as_u64()).unwrap_or(0))
                        .wrapping_add(u.get("screen_name").and_then(|v| v.as_str()).map_or(0, |s| s.len() as u64));
                }
            }
        }
        black_box(acc);
    });
    println!(
        "Q4|partial_tweets|cnt={}|chk={}|lazy={:6.2}|tok={:6.2}|tape={:6.2}",
        pt_cnt, pt_chk, g_pt_lazy, g_pt_tok, g_pt_tape
    );

    // 4.5 JSON Pointer lookup
    let (mut ptr_tw, mut ptr_citm) = (String::new(), String::new());
    let g_ptrtw_lazy = bench_gbps(tw.len(), || {
        let mut od = LazyOndemand::from_scratch(tw, &mut od_sc).unwrap();
        let v = od.root().unwrap().at_pointer("/statuses/99/user/screen_name").unwrap();
        ptr_tw = v.as_str().unwrap().unwrap().into_owned();
        od.into_scratch(&mut od_sc);
        black_box(ptr_tw.len());
    });
    let g_ptrcitm_lazy = bench_gbps(citm.len(), || {
        let mut od = LazyOndemand::from_scratch(citm, &mut od_sc).unwrap();
        let v = od.root().unwrap().at_pointer("/areaNames/205706005").unwrap();
        ptr_citm = v.as_str().unwrap().unwrap().into_owned();
        od.into_scratch(&mut od_sc);
        black_box(ptr_citm.len());
    });
    let (mut tok_tw_chk, mut tok_citm_chk) = (String::new(), String::new());
    let g_ptrtw_tok = bench_gbps(tw.len(), || {
        TokenOndemand::with_scratch(tw, &mut od_sc, |od| {
            let s = od
                .at_pointer("/statuses/99/user/screen_name")?
                .as_str_in(&mut sbuf)?
                .unwrap_or("");
            if tok_tw_chk.is_empty() {
                tok_tw_chk = s.to_owned();
            }
            black_box(s.len());
            Ok(())
        })
        .unwrap();
    });
    let g_ptrcitm_tok = bench_gbps(citm.len(), || {
        TokenOndemand::with_scratch(citm, &mut od_sc, |od| {
            let s = od
                .at_pointer("/areaNames/205706005")?
                .as_str_in(&mut sbuf)?
                .unwrap_or("");
            if tok_citm_chk.is_empty() {
                tok_citm_chk = s.to_owned();
            }
            black_box(s.len());
            Ok(())
        })
        .unwrap();
    });
    assert_eq!(tok_tw_chk, ptr_tw);
    assert_eq!(tok_citm_chk, ptr_citm);
    println!(
        "Q4|at_pointer|tw_sn={}|citm={}|tw_lazy={:6.2}|citm_lazy={:6.2}|tw_tok={:6.2}|citm_tok={:6.2}",
        ptr_tw, ptr_citm, g_ptrtw_lazy, g_ptrcitm_lazy, g_ptrtw_tok, g_ptrcitm_tok
    );

    // 4.6 canada coordinates sum
    let ch_feat = KeyChoker::new(&["features"]);
    let ch_geom = KeyChoker::new(&["geometry"]);
    let ch_coords = KeyChoker::new(&["coordinates"]);
    let (mut can_pts, mut can_sum) = (0usize, 0.0f64);
    let g_can_lazy = bench_gbps(can.len(), || {
        let (mut pts, mut s) = (0usize, 0.0f64);
        let mut od = LazyOndemand::from_scratch(can, &mut od_sc).unwrap();
        od.root()
            .unwrap()
            .object_entries_choked(&ch_feat, |_, _, arr| {
                arr.array_items(|_, feat| {
                    feat.object_entries_choked(&ch_geom, |_, _, geom| {
                        geom.object_entries_choked(&ch_coords, |_, _, rings| {
                            rings.array_items(|_, ring| {
                                ring.array_items(|_, pt| {
                                    pt.array_items(|_, v| {
                                        s += v.as_f64()?.unwrap_or(0.0);
                                        Ok(true)
                                    })?;
                                    pts += 1;
                                    Ok(true)
                                })?;
                                Ok(true)
                            })?;
                            Ok(true)
                        })?;
                        Ok(true)
                    })?;
                    Ok(true)
                })?;
                Ok(true)
            })
            .unwrap();
        od.into_scratch(&mut od_sc);
        can_pts = pts;
        can_sum = s;
        black_box(s);
    });
    let (mut tok_can_pts, mut tok_can_sum) = (0usize, 0.0f64);
    let g_can_tok = bench_gbps(can.len(), || {
        let (mut pts, mut s) = (0usize, 0.0f64);
        TokenOndemand::with_scratch(can, &mut od_sc, |od| {
            let mut root = od.root()?.object()?;
            let mut feats = root.find_field("features")?.array()?;
            while let Some(mut feat) = feats.next_object()? {
                let mut geom = feat.find_field("geometry")?.object()?;
                let mut rings = geom.find_field("coordinates")?.array()?;
                while let Some(mut ring) = rings.next_array()? {
                    ring.for_each_f64_pair(|x, y| {
                        s += x + y;
                        pts += 1;
                    })?;
                }
            }
            Ok(())
        })
        .unwrap();
        tok_can_pts = pts;
        tok_can_sum = s;
        black_box(s);
    });
    assert_eq!(tok_can_pts, can_pts);
    assert!((tok_can_sum - can_sum).abs() < 1e-6);
    let g_can_tape = bench_gbps(can.len(), || {
        let mut s = 0.0f64;
        parse_tape_into(can, &mut scratch, &mut tape).unwrap();
        if let Some(feats) = tape.root().get("features") {
            for f in feats.array_iter() {
                if let Some(rings) = f.get("geometry").and_then(|g| g.get("coordinates")) {
                    for ring in rings.array_iter() {
                        for pt in ring.array_iter() {
                            for v in pt.array_iter() {
                                s += v.as_f64().unwrap_or(0.0);
                            }
                        }
                    }
                }
            }
        }
        black_box(s);
    });
    println!(
        "Q4|canada_coords|pts={}|sum={:.3}|lazy={:6.2}|tok={:6.2}|tape={:6.2}",
        can_pts, can_sum, g_can_lazy, g_can_tok, g_can_tape
    );

    println!("\n[SUITE 5] Multi-Document NDJSON (amazon_cellphones & 400k logs)");
    let amz_one = std::fs::read_to_string(ex_dir.join("amazon_cellphones.ndjson")).unwrap();
    let mut amz_big = String::with_capacity(amz_one.len() * 100 + 64);
    for _ in 0..100 {
        amz_big.push_str(&amz_one);
    }

    let fold_amz_doc = |doc: LazyValue<'_, '_>, mp: &mut HashMap<String, (f64, u64)>| -> Result<(), tanukijson::JsonParseError> {
        let (mut br, mut rat, mut rev, mut header) = (std::borrow::Cow::Borrowed(""), 0.0f64, 0u64, false);
        doc.array_items(|idx, v| {
            match idx {
                1 => br = v.as_str()?.unwrap_or(std::borrow::Cow::Borrowed("")),
                5 => {
                    if let Some(r) = v.as_f64()? {
                        rat = r;
                    } else {
                        header = true;
                        return Ok(false);
                    }
                }
                7 => rev = v.as_u64()?.unwrap_or(0),
                _ => v.skip()?,
            }
            Ok(idx < 7)
        })?;
        if !header {
            if let Some(e) = mp.get_mut(br.as_ref()) {
                e.0 += rat * rev as f64;
                e.1 += rev;
            } else {
                mp.insert(br.into_owned(), (rat * rev as f64, rev));
            }
        }
        Ok(())
    };

    let mut amz_brands = 0usize;
    let mut amz_rev = 0u64;
    let g_amz_lazy_1t = bench_gbps(amz_big.len(), || {
        let mut mp = HashMap::new();
        for_each_ndjson_lazy_batch(&amz_big, &mut od_sc, |doc| {
            fold_amz_doc(doc, &mut mp)?;
            Ok(true)
        })
        .unwrap();
        amz_brands = mp.len();
        amz_rev = mp.values().map(|v| v.1).sum();
        black_box(amz_rev);
    });
    let (mut amz_tok_brands, mut amz_tok_rev) = (0usize, 0u64);
    let g_amz_tok_1t = bench_gbps(amz_big.len(), || {
        let mut mp: HashMap<String, (f64, u64)> = HashMap::new();
        for_each_ndjson_token_batch(&amz_big, &mut od_sc, |doc| {
            let mut arr = doc.array()?;
            let _ = arr.next_value()?;
            let br = arr
                .next_value()?
                .map(|v| v.as_str())
                .transpose()?
                .flatten()
                .unwrap_or(std::borrow::Cow::Borrowed(""));
            let _ = arr.next_value()?;
            let _ = arr.next_value()?;
            let _ = arr.next_value()?;
            let Some(rat_v) = arr.next_value()? else {
                return Ok(true);
            };
            let Some(rat) = rat_v.as_f64()? else {
                return Ok(true);
            };
            let _ = arr.next_value()?;
            let rev = arr
                .next_value()?
                .map(|v| v.as_u64())
                .transpose()?
                .flatten()
                .unwrap_or(0);
            if let Some(e) = mp.get_mut(br.as_ref()) {
                e.0 += rat * rev as f64;
                e.1 += rev;
            } else {
                mp.insert(br.into_owned(), (rat * rev as f64, rev));
            }
            Ok(true)
        })
        .unwrap();
        amz_tok_brands = mp.len();
        amz_tok_rev = mp.values().map(|v| v.1).sum();
        black_box(amz_tok_rev);
    });
    assert_eq!((amz_tok_brands, amz_tok_rev), (amz_brands, amz_rev));
    let g_amz_lazy_par = bench_gbps(amz_big.len(), || {
        let chunks = scan_ndjson_lazy_par(&amz_big, |doc| {
            let (mut br, mut rat, mut rev, mut header) = (String::new(), 0.0f64, 0u64, false);
            doc.array_items(|idx, v| {
                match idx {
                    1 => br = v.as_str()?.map(|s| s.into_owned()).unwrap_or_default(),
                    5 => {
                        if let Some(r) = v.as_f64()? {
                            rat = r;
                        } else {
                            header = true;
                            return Ok(false);
                        }
                    }
                    7 => rev = v.as_u64()?.unwrap_or(0),
                    _ => v.skip()?,
                }
                Ok(idx < 7)
            })?;
            Ok((!header).then_some((br, rat, rev)))
        })
        .unwrap();
        black_box(chunks.len());
    });
    let g_amz_tape_par = bench_gbps(amz_big.len(), || {
        let rows = scan_ndjson_tape_par(&amz_big, |t| {
            let r = t.root();
            let mut it = r.array_iter();
            let _ = it.next()?;
            let br = it.next()?.as_str()?.to_owned();
            let (_, _, _, rat_v, _, rev_v) = (it.next(), it.next(), it.next(), it.next()?, it.next(), it.next()?);
            let rat = rat_v.as_f64()?;
            let rev = rev_v.as_u64()?;
            Some((br, rat, rev))
        })
        .unwrap();
        black_box(rows.len());
    });
    println!(
        "N5|amazon_cellphones_100x|bytes={}|brands={}|rev={}|lazy_1t={:6.2}|tok_1t={:6.2}|lazy_par={:6.2}|tape_par={:6.2}",
        amz_big.len(),
        amz_brands,
        amz_rev,
        g_amz_lazy_1t,
        g_amz_tok_1t,
        g_amz_lazy_par,
        g_amz_tape_par
    );

    // 5B. Identical 400k NDJSON logs
    let mut nd400 = String::with_capacity(400_000 * 136);
    let regions = ["us-east-1", "us-west-2", "eu-west-1", "ap-south-1"];
    let msgs = ["healthy heartbeat tick", "disk timeout on nvme0"];
    for i in 0u64..400_000 {
        let status = if i % 200 == 42 { "error" } else { "ok" };
        let reg = regions[(i % 4) as usize];
        let lat = (i.wrapping_mul(37) + 13) % 10_000;
        let msg = if i % 100 == 7 { msgs[1] } else { msgs[0] };
        let _ = writeln!(
            nd400,
            "{{\"id\":{i},\"status\":\"{status}\",\"region\":\"{reg}\",\"latency_us\":{lat},\"msg\":\"{msg}\"}}"
        );
    }
    let nd_fnv = fnv1a(nd400.as_bytes());
    let plan_lat = ProjectionPlan::compile(&[ColSpec {
        pointer: "/latency_us",
        kind: ColKind::I64,
    }])
    .unwrap();
    let cfg_proj = ProjectorConfig {
        unique_keys_early_exit: true,
        ..ProjectorConfig::default()
    };
    let mask_err = JsonMask::literal(br#""status":"error""#).unwrap();
    let ch_err_id = KeyChoker::new(&["status", "id"]);
    let ch_err_lat = KeyChoker::new(&["status", "latency_us"]);

    // 5B-1: Full SumI64 /latency_us
    let ch_lat = KeyChoker::new(&["latency_us"]);
    let mut sum_all = 0i64;
    let g_nd_tape_1t = bench_gbps(nd400.len(), || {
        let mut s = 0i64;
        for_each_ndjson_tape_batch(&nd400, &mut scratch, &mut tape, |tp| {
            s += tp.root().get("latency_us").and_then(|v| v.as_i64()).unwrap_or(0);
        })
        .unwrap();
        sum_all = s;
        black_box(s);
    });
    let g_nd_lazy_1t = bench_gbps(nd400.len(), || {
        let mut s = 0i64;
        for_each_ndjson_lazy_batch(&nd400, &mut od_sc, |doc| {
            doc.object_entries_choked(&ch_lat, |_, _, v| {
                s += v.as_i64()?.unwrap_or(0);
                Ok(false)
            })?;
            Ok(true)
        })
        .unwrap();
        black_box(s);
    });
    let g_nd_find_1t = bench_gbps(nd400.len(), || {
        let mut s = 0i64;
        for_each_ndjson_lazy_batch(&nd400, &mut od_sc, |doc| {
            if let Some(Some(v)) = doc.find_field_with("latency_us", |v| v.as_i64())? {
                s += v;
            }
            Ok(true)
        })
        .unwrap();
        black_box(s);
    });
    let mut tok_sum_all = 0i64;
    let g_nd_tok_1t = bench_gbps(nd400.len(), || {
        let mut s = 0i64;
        for_each_ndjson_token_batch(&nd400, &mut od_sc, |doc| {
            if let Some(v) = doc.object()?.find_field("latency_us")?.as_i64()? {
                s += v;
            }
            Ok(true)
        })
        .unwrap();
        tok_sum_all = s;
        black_box(s);
    });
    assert_eq!(tok_sum_all, sum_all);
    let run_venturi_sum = || -> i64 {
        project_ndjson_par(&nd400, &plan_lat, &cfg_proj, |b| {
            b.i64_slice(0).unwrap().iter().copied().sum::<i64>()
        })
        .unwrap()
        .into_iter()
        .sum()
    };
    assert_eq!(run_venturi_sum(), sum_all);
    let g_nd_venturi_mt = bench_gbps(nd400.len(), || {
        black_box(run_venturi_sum());
    });

    // 5B-2: Selective status=="error" (0.5%) -> CollectU64 /id
    let run_sel_strict = || -> Vec<u64> {
        scan_ndjson_mask_slice_par(&nd400, &mask_err, |line, _ci, sc| {
            let mut od = LazyOndemand::from_scratch(line, sc).ok()?;
            let (mut is_err, mut id) = (false, None);
            let _ = od.root().ok()?.object_entries_choked(&ch_err_id, |slot, _, v| {
                if slot == 0 {
                    is_err = v.as_str()?.as_deref() == Some("error");
                    if !is_err {
                        return Ok(false);
                    }
                } else {
                    id = v.as_u64()?;
                }
                Ok(true)
            });
            od.into_scratch(sc);
            if is_err { id } else { None }
        })
    };
    let run_sel_fast = || -> Vec<u64> {
        scan_ndjson_mask_slice_par(&nd400, &mask_err, |line, _ci, _sc| {
            extract_u64_after_key(line.as_bytes(), br#""id":"#)
        })
    };
    let err_ids = run_sel_strict();
    let err_cnt = err_ids.len();
    let err_id_sum: u64 = err_ids.iter().sum();
    assert_eq!(run_sel_fast().into_iter().sum::<u64>(), err_id_sum);
    let g_nd_sel_strict_mt = bench_gbps(nd400.len(), || {
        let v = run_sel_strict();
        black_box(v.len());
    });
    let g_nd_sel_fast_mt = bench_gbps(nd400.len(), || {
        let v = run_sel_fast();
        black_box(v.len());
    });

    // 5B-3: Selective status=="error" && latency_us > 5000 -> SumI64 /latency_us
    let run_agg_strict = || -> i64 {
        scan_ndjson_mask_slice_par(&nd400, &mask_err, |line, _ci, sc| {
            let mut od = LazyOndemand::from_scratch(line, sc).ok()?;
            let (mut is_err, mut lat) = (false, None);
            let _ = od.root().ok()?.object_entries_choked(&ch_err_lat, |slot, _, v| {
                if slot == 0 {
                    is_err = v.as_str()?.as_deref() == Some("error");
                    if !is_err {
                        return Ok(false);
                    }
                } else {
                    lat = v.as_i64()?;
                }
                Ok(true)
            });
            od.into_scratch(sc);
            (is_err && lat.is_some_and(|x| x > 5000)).then(|| lat.unwrap())
        })
        .into_iter()
        .sum()
    };
    let run_agg_fast = || -> i64 {
        scan_ndjson_mask_slice_par(&nd400, &mask_err, |line, _ci, _sc| {
            extract_i64_after_key(line.as_bytes(), br#""latency_us":"#).filter(|&x| x > 5000)
        })
        .into_iter()
        .sum()
    };
    let filt_sum = run_agg_strict();
    assert_eq!(run_agg_fast(), filt_sum);
    let g_nd_agg_strict_mt = bench_gbps(nd400.len(), || {
        black_box(run_agg_strict());
    });
    let g_nd_agg_fast_mt = bench_gbps(nd400.len(), || {
        black_box(run_agg_fast());
    });

    // 5B-4: VenturiStore Tier 2 (shredded .tvs in memory)
    let mut vstore = VenturiStore::new();
    vstore.ingest_ndjson(&nd400).unwrap();
    assert_eq!(
        vstore
            .query()
            .where_dict_eq("/status", "error")
            .collect_u64("/id")
            .unwrap()
            .0
            .len(),
        err_cnt
    );
    assert_eq!(
        vstore
            .query()
            .where_dict_eq("/status", "error")
            .where_i64_gt("/latency_us", 5000)
            .sum_i64("/latency_us")
            .unwrap()
            .0,
        filt_sum
    );
    let g_nd_t2_sel = bench_gbps(nd400.len(), || {
        let (res, _) = vstore
            .query()
            .where_dict_eq("/status", "error")
            .collect_u64("/id")
            .unwrap();
        black_box(res.len());
    });
    let g_nd_t2_agg = bench_gbps(nd400.len(), || {
        let (res, _) = vstore
            .query()
            .where_dict_eq("/status", "error")
            .where_i64_gt("/latency_us", 5000)
            .sum_i64("/latency_us")
            .unwrap();
        black_box(res);
    });

    // 5B-5: 1T apples-to-apples (set_global_threads(1))
    tanukijson::set_global_threads(1);
    let g_nd_venturi_1t = bench_gbps(nd400.len(), || {
        black_box(run_venturi_sum());
    });
    let g_nd_sel_strict_1t = bench_gbps(nd400.len(), || {
        let v = run_sel_strict();
        black_box(v.len());
    });
    let g_nd_agg_strict_1t = bench_gbps(nd400.len(), || {
        black_box(run_agg_strict());
    });
    let g_nd_agg_fast_1t = bench_gbps(nd400.len(), || {
        black_box(run_agg_fast());
    });

    println!(
        "N5|ndjson_400k|bytes={}|fnv={}|sum_all={}|err_cnt={}|err_id_sum={}|filt_sum={}|tape_1t={:6.2}|lazy_1t={:6.2}|find_1t={:6.2}|tok_1t={:6.2}|venturi_mt={:6.2}|venturi_1t={:6.2}|sel_strict_mt={:6.2}|sel_fast_mt={:6.2}|sel_strict_1t={:6.2}|agg_strict_mt={:6.2}|agg_fast_mt={:6.2}|agg_strict_1t={:6.2}|agg_fast_1t={:6.2}|t2_sel={:6.2}|t2_agg={:6.2}",
        nd400.len(),
        nd_fnv,
        sum_all,
        err_cnt,
        err_id_sum,
        filt_sum,
        g_nd_tape_1t,
        g_nd_lazy_1t,
        g_nd_find_1t,
        g_nd_tok_1t,
        g_nd_venturi_mt,
        g_nd_venturi_1t,
        g_nd_sel_strict_mt,
        g_nd_sel_fast_mt,
        g_nd_sel_strict_1t,
        g_nd_agg_strict_mt,
        g_nd_agg_fast_mt,
        g_nd_agg_strict_1t,
        g_nd_agg_fast_1t,
        g_nd_t2_sel,
        g_nd_t2_agg
    );
}
