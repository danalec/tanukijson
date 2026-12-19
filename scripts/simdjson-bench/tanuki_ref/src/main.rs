use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::hash::{BuildHasherDefault, Hasher};
use std::hint::black_box;
use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;
use tanukijson::ondemand::for_each_ndjson_lazy_batch_bytes;
use tanukijson::tape::for_each_ndjson_tape_batch_bytes;
use tanukijson::tesla::store::{PackBuilder, scan_ndjson_mask_slice_par, scan_ndjson_slice};
use tanukijson::tesla::{
    DEFAULT_BLOCK_BYTES, JsonMask, NibblePrefilter, build_query512, build_query512_any,
    extract_i64_after_key, extract_u64_after_key,
};
use tanukijson::venturi::{
    ColKind, ColSpec, ProjectionPlan, ProjectorConfig, VenturiStore, project_ndjson_par_bytes,
};
use tanukijson::{
    AdaptiveQuery, EngineRoute, FlatArena, KeyChoker, LazyOndemand, LazyValue, ParserScratch,
    SlimBitmasks, StringSpan, Tape, TokenOndemand, TokenValue, effective_threads,
    for_each_ndjson_token_batch, for_each_ndjson_token_batch_bytes, global_pool,
    minify_bytes_checked_into, minify_into, parse_flat_bytes_into, parse_tape_bytes_into,
    parse_tape_into, scan_slim_bitmasks_into, scan_tokens_only_bytes_into, scan_tokens_only_into,
    set_global_threads, validate_utf8_str,
};

thread_local! {
    static TLS_SCRATCH: RefCell<ParserScratch> = RefCell::new(ParserScratch::with_capacity(2 * 1024 * 1024));
    static TLS_SBUF: RefCell<Vec<u8>> = RefCell::new(Vec::with_capacity(4096));
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[derive(Default)]
struct FnvHasher(u64);

impl Hasher for FnvHasher {
    #[inline(always)]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline(always)]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = if self.0 == 0 {
            0xcbf2_9ce4_8422_2325
        } else {
            self.0
        };
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        self.0 = h;
    }
}

type AmzMap = HashMap<String, (f64, u64), BuildHasherDefault<FnvHasher>>;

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

fn split_ndjson_chunks(bytes: &[u8], n_chunks: usize) -> Vec<(usize, usize)> {
    let mut chunks = Vec::with_capacity(n_chunks);
    if bytes.is_empty() || n_chunks == 0 {
        return chunks;
    }
    let step = (bytes.len() / n_chunks).max(1);
    let mut pos = 0usize;
    while pos < bytes.len() {
        let mut end = if chunks.len() + 1 == n_chunks {
            bytes.len()
        } else {
            (pos + step).min(bytes.len())
        };
        while end < bytes.len() && bytes[end] != b'\n' {
            end += 1;
        }
        if end < bytes.len() {
            end += 1;
        }
        chunks.push((pos, end));
        pos = end;
    }
    chunks
}

#[inline(always)]
fn validate_utf8(bytes: &[u8]) -> &str {
    validate_utf8_str(bytes).expect("invalid utf-8")
}

#[inline(always)]
fn open_lazy<'a>(b: &'a [u8], trust_utf8: bool, od_sc: &mut ParserScratch) -> LazyOndemand<'a> {
    if trust_utf8 {
        LazyOndemand::from_scratch(unsafe { std::str::from_utf8_unchecked(b) }, od_sc).unwrap()
    } else {
        LazyOndemand::from_bytes_scratch(b, od_sc).unwrap()
    }
}

#[inline(always)]
fn with_tok<'a, R, F>(b: &'a [u8], trust_utf8: bool, od_sc: &mut ParserScratch, f: F) -> R
where
    F: FnOnce(&mut TokenOndemand<'a, '_>) -> Result<R, tanukijson::JsonParseError>,
{
    if trust_utf8 {
        TokenOndemand::with_scratch(unsafe { std::str::from_utf8_unchecked(b) }, od_sc, f).unwrap()
    } else {
        TokenOndemand::with_bytes_scratch(b, od_sc, f).unwrap()
    }
}

struct Corpus {
    name: &'static str,
    bytes: Vec<u8>,
}

impl Corpus {
    fn as_str(&self) -> &str {
        // Pre-validated at corpus load for explicit pre-validated `_str` columns.
        unsafe { std::str::from_utf8_unchecked(&self.bytes) }
    }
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

fn fold_amz_doc_lazy(
    doc: LazyValue<'_, '_>,
    mp: &mut AmzMap,
) -> Result<(), tanukijson::JsonParseError> {
    let (mut br, mut rat, mut rev, mut header) =
        (std::borrow::Cow::Borrowed(""), 0.0f64, 0u64, false);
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
}

#[inline(always)]
fn fold_amz_doc_tok(
    doc: TokenValue<'_, '_, '_>,
    sbuf: &mut Vec<u8>,
    mp: &mut AmzMap,
) -> Result<bool, tanukijson::JsonParseError> {
    let mut arr = doc.array()?;
    let _ = arr.skip_next()?;
    let br = arr.next_str_in(sbuf)?.flatten().unwrap_or("");
    let _ = arr.skip_next()?;
    let _ = arr.skip_next()?;
    let _ = arr.skip_next()?;
    let Some(rat_v) = arr.next_value()? else {
        return Ok(true);
    };
    let Some(rat) = rat_v.as_f64()? else {
        return Ok(true);
    };
    let _ = arr.skip_next()?;
    let rev = arr
        .next_value()?
        .map(|v| v.as_u64())
        .transpose()?
        .flatten()
        .unwrap_or(0);
    if let Some(e) = mp.get_mut(br) {
        e.0 += rat * rev as f64;
        e.1 += rev;
    } else {
        mp.insert(br.to_owned(), (rat * rev as f64, rev));
    }
    Ok(true)
}

fn fold_amz_chunk_tok(
    chunk: &str,
    sc: &mut ParserScratch,
    sbuf: &mut Vec<u8>,
    mp: &mut AmzMap,
) -> Result<(), tanukijson::JsonParseError> {
    for_each_ndjson_token_batch(chunk, sc, |doc| fold_amz_doc_tok(doc, sbuf, mp))
}

fn fold_amz_chunk_tok_bytes(
    chunk: &[u8],
    sc: &mut ParserScratch,
    sbuf: &mut Vec<u8>,
    mp: &mut AmzMap,
) -> Result<(), tanukijson::JsonParseError> {
    for_each_ndjson_token_batch_bytes(chunk, sc, |doc| fold_amz_doc_tok(doc, sbuf, mp))
}

fn run_duid_lazy_impl(b: &[u8], trust_utf8: bool, od_sc: &mut ParserScratch, uids: &mut Vec<u64>) {
    let ch_duid_root = KeyChoker::new(&["statuses"]);
    let ch_duid_tw = KeyChoker::new(&["user", "retweeted_status"]);
    let ch_user = KeyChoker::new(&["user"]);
    let ch_id = KeyChoker::new(&["id"]);
    uids.clear();
    let mut od = open_lazy(b, trust_utf8, od_sc);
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
    od.into_scratch(od_sc);
    black_box(uids.len());
}

fn run_duid_tok_impl(
    b: &[u8],
    trust_utf8: bool,
    od_sc: &mut ParserScratch,
    uids: &mut Vec<u64>,
) -> usize {
    uids.clear();
    with_tok(b, trust_utf8, od_sc, |od| {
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
    });
    black_box(uids.len());
    uids.len()
}

fn run_top_lazy_impl(
    b: &[u8],
    trust_utf8: bool,
    od_sc: &mut ParserScratch,
    out: &mut (i64, String, String),
) {
    let ch_root = KeyChoker::new(&["statuses"]);
    let ch_top = KeyChoker::new(&["text", "user", "retweet_count"]);
    let ch_sn = KeyChoker::new(&["screen_name"]);
    out.0 = -1;
    let mut od = open_lazy(b, trust_utf8, od_sc);
    od.root()
        .unwrap()
        .object_entries_choked(&ch_root, |_, _, st| {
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
                if rtc <= 60 && rtc >= out.0 {
                    out.0 = rtc;
                    if let Some(s) = sn {
                        out.1 = s.into_owned();
                    }
                    if let Some(s) = txt {
                        out.2 = s.into_owned();
                    }
                }
                Ok(true)
            })?;
            Ok(true)
        })
        .unwrap();
    od.into_scratch(od_sc);
    black_box(out.0);
}

fn run_top_tok_impl(
    b: &[u8],
    trust_utf8: bool,
    od_sc: &mut ParserScratch,
    sbuf: &mut Vec<u8>,
) -> (i64, u64) {
    let mut br = -1i64;
    let mut best_fnv = 0u64;
    let (mut bsn, mut btxt): (Option<StringSpan>, Option<StringSpan>) = (None, None);
    with_tok(b, trust_utf8, od_sc, |od| {
        let mut root = od.root()?.object()?;
        let mut sts = root.find_field("statuses")?.array()?;
        while let Some(mut t) = sts.next_object()? {
            let txt = t.find_field("text")?.raw_string_span()?;
            let sn = t
                .find_field("user")?
                .object()?
                .find_field("screen_name")?
                .raw_string_span()?;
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
            let _ = od.decode_string_span(sp, sbuf)?;
        }
        if let Some(sp) = btxt {
            best_fnv = fnv1a(od.decode_string_span(sp, sbuf)?.as_bytes());
        }
        Ok(())
    });
    black_box((br, best_fnv));
    (br, best_fnv)
}

fn run_find_lazy_impl(
    b: &[u8],
    trust_utf8: bool,
    od_sc: &mut ParserScratch,
    found_txt: &mut String,
) {
    let ch_root = KeyChoker::new(&["statuses"]);
    let ch_find = KeyChoker::new(&["id", "text"]);
    let mut od = open_lazy(b, trust_utf8, od_sc);
    od.root()
        .unwrap()
        .object_entries_choked(&ch_root, |_, _, st| {
            st.array_items(|_, t| {
                let (mut match_id, mut txt) = (false, None);
                t.object_entries_choked(&ch_find, |slot, _, v| {
                    if slot == 0 {
                        match_id = v.as_u64()? == Some(505874901689851904);
                        if !match_id {
                            return Ok(false);
                        }
                    } else {
                        txt = v.as_str()?.map(|x| x.into_owned());
                    }
                    Ok(true)
                })?;
                if match_id {
                    if let Some(x) = txt {
                        *found_txt = x;
                    }
                    return Ok(false);
                }
                Ok(true)
            })?;
            Ok(false)
        })
        .unwrap();
    od.into_scratch(od_sc);
    black_box(found_txt.len());
}

fn run_find_tok_impl(
    b: &[u8],
    trust_utf8: bool,
    od_sc: &mut ParserScratch,
    sbuf: &mut Vec<u8>,
) -> u64 {
    let mut tok_find_fnv = 0u64;
    with_tok(b, trust_utf8, od_sc, |od| {
        let mut root = od.root()?.object()?;
        let mut sts = root.find_field("statuses")?.array()?;
        while let Some(mut t) = sts.next_object()? {
            if t.find_field("id")?.as_u64()? == Some(505874901689851904) {
                if let Some(txt) = t.find_field("text")?.as_str_in(sbuf)? {
                    tok_find_fnv = fnv1a(txt.as_bytes());
                }
                t.abandon();
                break;
            }
        }
        sts.abandon();
        root.abandon();
        Ok(())
    });
    black_box(tok_find_fnv);
    tok_find_fnv
}

fn run_pt_lazy_impl(b: &[u8], trust_utf8: bool, od_sc: &mut ParserScratch) -> (usize, u64) {
    let ch_root = KeyChoker::new(&["statuses"]);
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
    let (mut cnt, mut acc) = (0usize, 0u64);
    let mut od = open_lazy(b, trust_utf8, od_sc);
    od.root()
        .unwrap()
        .object_entries_choked(&ch_root, |_, _, st| {
            st.array_items(|_, t| {
                t.object_entries_choked(&ch_pt, |slot, _, v| {
                    match slot {
                        0 | 2 => acc = acc.wrapping_add(v.as_str()?.map_or(0, |x| x.len() as u64)),
                        1 | 3 | 5 | 6 => acc = acc.wrapping_add(v.as_u64()?.unwrap_or(0)),
                        _ => {
                            v.object_entries_choked(&ch_pt_u, |us, _, uv| {
                                if us == 0 {
                                    acc = acc.wrapping_add(uv.as_u64()?.unwrap_or(0));
                                } else {
                                    acc = acc
                                        .wrapping_add(uv.as_str()?.map_or(0, |x| x.len() as u64));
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
    od.into_scratch(od_sc);
    black_box(acc);
    (cnt, acc)
}

fn run_pt_tok_impl(
    b: &[u8],
    trust_utf8: bool,
    od_sc: &mut ParserScratch,
    sbuf: &mut Vec<u8>,
) -> (usize, u64) {
    let (mut cnt, mut acc) = (0usize, 0u64);
    with_tok(b, trust_utf8, od_sc, |od| {
        let mut root = od.root()?.object()?;
        let mut sts = root.find_field("statuses")?.array()?;
        while let Some(mut t) = sts.next_object()? {
            let ca = t.find_field("created_at")?.as_str_in(sbuf)?.unwrap_or("");
            acc = acc.wrapping_add(ca.len() as u64);
            acc = acc.wrapping_add(t.find_field("id")?.as_u64()?.unwrap_or(0));
            let tx = t.find_field("text")?.as_str_in(sbuf)?.unwrap_or("");
            acc = acc.wrapping_add(tx.len() as u64);
            acc = acc.wrapping_add(
                t.find_field("in_reply_to_status_id")?
                    .as_u64()?
                    .unwrap_or(0),
            );
            let mut u = t.find_field("user")?.object()?;
            acc = acc.wrapping_add(u.find_field("id")?.as_u64()?.unwrap_or(0));
            let sn = u.find_field("screen_name")?.as_str_in(sbuf)?.unwrap_or("");
            acc = acc.wrapping_add(sn.len() as u64);
            drop(u);
            acc = acc.wrapping_add(t.find_field("retweet_count")?.as_u64()?.unwrap_or(0));
            acc = acc.wrapping_add(t.find_field("favorite_count")?.as_u64()?.unwrap_or(0));
            cnt += 1;
        }
        Ok(())
    });
    black_box(acc);
    (cnt, acc)
}

fn run_can_lazy_impl(b: &[u8], trust_utf8: bool, od_sc: &mut ParserScratch) -> (usize, f64) {
    let ch_feat = KeyChoker::new(&["features"]);
    let ch_geom = KeyChoker::new(&["geometry"]);
    let ch_coords = KeyChoker::new(&["coordinates"]);
    let (mut pts, mut sum) = (0usize, 0.0f64);
    let mut od = open_lazy(b, trust_utf8, od_sc);
    od.root()
        .unwrap()
        .object_entries_choked(&ch_feat, |_, _, arr| {
            arr.array_items(|_, feat| {
                feat.object_entries_choked(&ch_geom, |_, _, geom| {
                    geom.object_entries_choked(&ch_coords, |_, _, rings| {
                        rings.array_items(|_, ring| {
                            ring.array_items(|_, pt| {
                                pt.array_items(|_, v| {
                                    sum += v.as_f64()?.unwrap_or(0.0);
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
    od.into_scratch(od_sc);
    black_box(sum);
    (pts, sum)
}

fn run_can_tok_impl(
    b: &[u8],
    trust_utf8: bool,
    od_sc: &mut ParserScratch,
    use_pair_helper: bool,
) -> (usize, f64) {
    let (mut pts, mut sum) = (0usize, 0.0f64);
    with_tok(b, trust_utf8, od_sc, |od| {
        let mut root = od.root()?.object()?;
        let mut feats = root.find_field("features")?.array()?;
        while let Some(mut feat) = feats.next_object()? {
            let mut geom = feat.find_field("geometry")?.object()?;
            let mut rings = geom.find_field("coordinates")?.array()?;
            while let Some(mut ring) = rings.next_array()? {
                if use_pair_helper {
                    ring.for_each_f64_pair(|x, y| {
                        sum += x + y;
                        pts += 1;
                    })?;
                } else {
                    while let Some(mut coord) = ring.next_array()? {
                        let x = coord
                            .next_value()?
                            .and_then(|v| v.as_f64().ok())
                            .flatten()
                            .unwrap_or(0.0);
                        let y = coord
                            .next_value()?
                            .and_then(|v| v.as_f64().ok())
                            .flatten()
                            .unwrap_or(0.0);
                        sum += x + y;
                        pts += 1;
                    }
                }
            }
        }
        Ok(())
    });
    black_box(sum);
    (pts, sum)
}

fn extract_err_id_strict(line: &str, ch_err_id: &KeyChoker, sc: &mut ParserScratch) -> Option<u64> {
    let mut od = LazyOndemand::from_scratch(line, sc).ok()?;
    let (mut is_err, mut id) = (false, None);
    let _ = od
        .root()
        .ok()?
        .object_entries_choked(ch_err_id, |slot, _, v| {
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
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!(
            "usage: {} <simdjson-data/jsonexamples> <simdjson/jsonexamples> [--threads N]",
            args[0]
        );
        std::process::exit(1);
    }
    let data_dir = Path::new(&args[1]);
    let ex_dir = Path::new(&args[2]);

    let mut req_threads: usize = 0;
    let mut ai = 3usize;
    while ai + 1 < args.len() {
        if args[ai] == "--threads" {
            req_threads = args[ai + 1].parse().unwrap_or(0);
            ai += 2;
        } else {
            ai += 1;
        }
    }
    if req_threads == 0
        && let Ok(v) = std::env::var("BENCH_THREADS")
    {
        req_threads = v.parse().unwrap_or(0);
    }
    if req_threads > 0 {
        set_global_threads(req_threads);
    }
    let nthr = effective_threads();

    // Pre-warm worker pool before timing any workload.
    global_pool().scope_units(nthr, 2, &|_, _| {});

    println!(
        "TANUKI_ARCH|avx512={}|avx2={}|threads={}",
        tanukijson::has_avx512_json(),
        tanukijson::has_avx2(),
        nthr
    );

    let corpora: Vec<Corpus> = CANONICAL
        .iter()
        .map(|&name| {
            let bytes = std::fs::read(data_dir.join(name)).expect("read corpus");
            let _ = std::str::from_utf8(&bytes).expect("corpus must be valid utf-8");
            Corpus { name, bytes }
        })
        .collect();

    println!(
        "\n[SUITE 1-3] 14 Corpora (UTF-8-validated &[u8] primary vs pre-validated &str secondary)"
    );
    let (
        mut gm_s1_tok_u8,
        mut gm_s1_tok_str,
        mut gm_s1_slim,
        mut gm_tape_u8,
        mut gm_tape_str,
        mut gm_flat_u8,
        mut gm_min_u8,
        mut gm_min_str,
        mut gm_ser,
    ) = (
        1.0f64, 1.0f64, 1.0f64, 1.0f64, 1.0f64, 1.0f64, 1.0f64, 1.0f64, 1.0f64,
    );

    let mut scratch = ParserScratch::with_capacity(4 * 1024 * 1024);
    let mut cidx = tanukijson::json_scan::CompactIndex::default();
    let mut slim = SlimBitmasks::new();
    let mut tape = Tape::with_capacity(64 * 1024, 256 * 1024);
    let mut flat = FlatArena::new();
    let mut min_out = Vec::with_capacity(4 * 1024 * 1024);
    let mut ser_out = Vec::with_capacity(4 * 1024 * 1024);

    for c in &corpora {
        let b = c.bytes.as_slice();
        let s = c.as_str();
        let n = b.len();

        let g_s1_tok_u8 = bench_gbps(n, || {
            scan_tokens_only_bytes_into(b, &mut cidx);
            black_box(cidx.ensure_utf8_valid(b).unwrap().len());
            black_box(cidx.tokens.len());
        });
        let g_s1_tok_str = bench_gbps(n, || {
            scan_tokens_only_into(s.as_bytes(), &mut cidx);
            black_box(cidx.tokens.len());
        });
        let g_s1_slim = bench_gbps(n, || {
            scan_slim_bitmasks_into(b, &mut slim);
            black_box(slim.num_blocks);
        });
        let g_tape_u8 = bench_gbps(n, || {
            parse_tape_bytes_into(b, &mut scratch, &mut tape).unwrap();
            black_box(tape.len());
        });
        let g_tape_str = bench_gbps(n, || {
            parse_tape_into(s, &mut scratch, &mut tape).unwrap();
            black_box(tape.len());
        });
        let g_flat_u8 = bench_gbps(n, || {
            parse_flat_bytes_into(b, &mut scratch, &mut flat).unwrap();
            black_box(flat.root().is_object());
        });
        let g_min_u8 = bench_gbps(n, || {
            minify_bytes_checked_into(b, &mut min_out).unwrap();
            black_box(min_out.len());
        });
        let g_min_str = bench_gbps(n, || {
            minify_into(s, &mut min_out).unwrap();
            black_box(min_out.len());
        });
        let min_len = min_out.len();

        parse_tape_bytes_into(b, &mut scratch, &mut tape).unwrap();
        let g_ser = bench_gbps(n, || {
            ser_out.clear();
            tape.root().to_json_into(&mut ser_out);
            black_box(ser_out.len());
        });
        let ser_len = ser_out.len();

        gm_s1_tok_u8 *= g_s1_tok_u8;
        gm_s1_tok_str *= g_s1_tok_str;
        gm_s1_slim *= g_s1_slim;
        gm_tape_u8 *= g_tape_u8;
        gm_tape_str *= g_tape_str;
        gm_flat_u8 *= g_flat_u8;
        gm_min_u8 *= g_min_u8;
        gm_min_str *= g_min_str;
        gm_ser *= g_ser;

        println!(
            "CORPUS|{:<20}|bytes={:8}|min_len={:8}|ser_len={:8}|s1_tok_u8={:6.2}|s1_tok_str={:6.2}|s1_slim={:6.2}|tape_u8={:6.2}|tape_str={:6.2}|flat_u8={:6.2}|min_u8={:6.2}|min_str={:6.2}|ser={:6.2}",
            c.name,
            n,
            min_len,
            ser_len,
            g_s1_tok_u8,
            g_s1_tok_str,
            g_s1_slim,
            g_tape_u8,
            g_tape_str,
            g_flat_u8,
            g_min_u8,
            g_min_str,
            g_ser
        );
    }
    let p = 1.0 / (corpora.len() as f64);
    println!(
        "GEOMEAN|14_CORPORA|s1_tok_u8={:6.2}|s1_tok_str={:6.2}|s1_slim={:6.2}|tape_u8={:6.2}|tape_str={:6.2}|flat_u8={:6.2}|min_u8={:6.2}|min_str={:6.2}|ser={:6.2}",
        gm_s1_tok_u8.powf(p),
        gm_s1_tok_str.powf(p),
        gm_s1_slim.powf(p),
        gm_tape_u8.powf(p),
        gm_tape_str.powf(p),
        gm_flat_u8.powf(p),
        gm_min_u8.powf(p),
        gm_min_str.powf(p),
        gm_ser.powf(p)
    );

    let find_c = |nm: &str| corpora.iter().find(|c| c.name == nm).unwrap();
    let tw = find_c("twitter.json");
    let can = find_c("canada.json");
    let citm = find_c("citm_catalog.json");
    let (tw_b, tw_s) = (tw.bytes.as_slice(), tw.as_str());
    let (can_b, can_s) = (can.bytes.as_slice(), can.as_str());
    let (citm_b, citm_s) = (citm.bytes.as_slice(), citm.as_str());

    println!("\n[SUITE 4] Canonical On-Demand / Query Benchmarks (&[u8] UTF-8 validated vs &str)");
    let mut od_sc = ParserScratch::with_capacity(tw_b.len().max(can_b.len()).max(citm_b.len()));
    let mut sbuf = Vec::with_capacity(4096);

    // 4.1 distinct_user_id
    let mut uids = Vec::with_capacity(256);
    let g_duid_lazy_u8 = bench_gbps(tw_b.len(), || {
        run_duid_lazy_impl(tw_b, false, &mut od_sc, &mut uids)
    });
    let g_duid_lazy_str = bench_gbps(tw_b.len(), || {
        run_duid_lazy_impl(tw_s.as_bytes(), true, &mut od_sc, &mut uids)
    });
    let uid_raw = uids.len();
    let uid_distinct: HashSet<u64> = uids.iter().copied().collect();
    let mut tok_uid_raw = 0usize;
    let g_duid_tok_u8 = bench_gbps(tw_b.len(), || {
        tok_uid_raw = run_duid_tok_impl(tw_b, false, &mut od_sc, &mut uids);
    });
    let g_duid_tok_str = bench_gbps(tw_b.len(), || {
        tok_uid_raw = run_duid_tok_impl(tw_s.as_bytes(), true, &mut od_sc, &mut uids);
    });
    assert_eq!(tok_uid_raw, uid_raw);
    let g_duid_tape_u8 = bench_gbps(tw_b.len(), || {
        uids.clear();
        parse_tape_bytes_into(tw_b, &mut scratch, &mut tape).unwrap();
        if let Some(arr) = tape.root().get("statuses") {
            for t in arr.array_iter() {
                if let Some(id) = t
                    .get("user")
                    .and_then(|u| u.get("id"))
                    .and_then(|v| v.as_u64())
                {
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
        "Q4|distinct_user_id|count={}|raw={}|tok_u8={:6.2}|tok_str={:6.2}|lazy_u8={:6.2}|lazy_str={:6.2}|tape_u8={:6.2}",
        uid_distinct.len(),
        uid_raw,
        g_duid_tok_u8,
        g_duid_tok_str,
        g_duid_lazy_u8,
        g_duid_lazy_str,
        g_duid_tape_u8
    );

    // 4.2 top_tweet (max_retweet_count = 60)
    let mut top_out = (-1i64, String::new(), String::new());
    let g_top_lazy_u8 = bench_gbps(tw_b.len(), || {
        run_top_lazy_impl(tw_b, false, &mut od_sc, &mut top_out)
    });
    let g_top_lazy_str = bench_gbps(tw_b.len(), || {
        run_top_lazy_impl(tw_s.as_bytes(), true, &mut od_sc, &mut top_out)
    });
    let (best_rt, best_sn, best_txt) = top_out;
    let (mut tok_best_rt, mut tok_best_fnv) = (-1i64, 0u64);
    let g_top_tok_u8 = bench_gbps(tw_b.len(), || {
        let (r, f) = run_top_tok_impl(tw_b, false, &mut od_sc, &mut sbuf);
        tok_best_rt = r;
        tok_best_fnv = f;
    });
    let g_top_tok_str = bench_gbps(tw_b.len(), || {
        let (r, f) = run_top_tok_impl(tw_s.as_bytes(), true, &mut od_sc, &mut sbuf);
        tok_best_rt = r;
        tok_best_fnv = f;
    });
    assert_eq!(tok_best_rt, best_rt);
    assert_eq!(tok_best_fnv, fnv1a(best_txt.as_bytes()));
    let g_top_tape_u8 = bench_gbps(tw_b.len(), || {
        let (mut br, mut bsn, mut btxt) = (-1i64, "", "");
        parse_tape_bytes_into(tw_b, &mut scratch, &mut tape).unwrap();
        if let Some(arr) = tape.root().get("statuses") {
            for t in arr.array_iter() {
                if let Some(rtc) = t.get("retweet_count").and_then(|v| v.as_i64())
                    && rtc <= 60
                    && rtc >= br
                {
                    br = rtc;
                    bsn = t
                        .get("user")
                        .and_then(|u| u.get("screen_name"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    btxt = t.get("text").and_then(|v| v.as_str()).unwrap_or("");
                }
            }
        }
        black_box((br, bsn.len() + btxt.len()));
    });
    println!(
        "Q4|top_tweet|rt={}|sn={}|txt_fnv={}|tok_u8={:6.2}|tok_str={:6.2}|lazy_u8={:6.2}|lazy_str={:6.2}|tape_u8={:6.2}",
        best_rt,
        best_sn,
        fnv1a(best_txt.as_bytes()),
        g_top_tok_u8,
        g_top_tok_str,
        g_top_lazy_u8,
        g_top_lazy_str,
        g_top_tape_u8
    );

    // 4.3 find_tweet (id = 505874901689851904)
    let mut found_txt = String::new();
    let g_find_lazy_u8 = bench_gbps(tw_b.len(), || {
        run_find_lazy_impl(tw_b, false, &mut od_sc, &mut found_txt)
    });
    let g_find_lazy_str = bench_gbps(tw_b.len(), || {
        run_find_lazy_impl(tw_s.as_bytes(), true, &mut od_sc, &mut found_txt)
    });
    let mut tok_find_fnv = 0u64;
    let g_find_tok_u8 = bench_gbps(tw_b.len(), || {
        tok_find_fnv = run_find_tok_impl(tw_b, false, &mut od_sc, &mut sbuf);
    });
    let g_find_tok_str = bench_gbps(tw_b.len(), || {
        tok_find_fnv = run_find_tok_impl(tw_s.as_bytes(), true, &mut od_sc, &mut sbuf);
    });
    assert_eq!(tok_find_fnv, fnv1a(found_txt.as_bytes()));
    let g_find_tape_u8 = bench_gbps(tw_b.len(), || {
        parse_tape_bytes_into(tw_b, &mut scratch, &mut tape).unwrap();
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
        "Q4|find_tweet|txt_fnv={}|tok_u8={:6.2}|tok_str={:6.2}|lazy_u8={:6.2}|lazy_str={:6.2}|tape_u8={:6.2}",
        fnv1a(found_txt.as_bytes()),
        g_find_tok_u8,
        g_find_tok_str,
        g_find_lazy_u8,
        g_find_lazy_str,
        g_find_tape_u8
    );

    // 4.4 partial_tweets
    let (mut pt_cnt, mut pt_chk) = (0usize, 0u64);
    let g_pt_lazy_u8 = bench_gbps(tw_b.len(), || {
        let (c, k) = run_pt_lazy_impl(tw_b, false, &mut od_sc);
        pt_cnt = c;
        pt_chk = k;
    });
    let g_pt_lazy_str = bench_gbps(tw_b.len(), || {
        let (c, k) = run_pt_lazy_impl(tw_s.as_bytes(), true, &mut od_sc);
        pt_cnt = c;
        pt_chk = k;
    });
    let (mut tok_pt_cnt, mut tok_pt_chk) = (0usize, 0u64);
    let g_pt_tok_u8 = bench_gbps(tw_b.len(), || {
        let (c, k) = run_pt_tok_impl(tw_b, false, &mut od_sc, &mut sbuf);
        tok_pt_cnt = c;
        tok_pt_chk = k;
    });
    let g_pt_tok_str = bench_gbps(tw_b.len(), || {
        let (c, k) = run_pt_tok_impl(tw_s.as_bytes(), true, &mut od_sc, &mut sbuf);
        tok_pt_cnt = c;
        tok_pt_chk = k;
    });
    assert_eq!((tok_pt_cnt, tok_pt_chk), (pt_cnt, pt_chk));
    let g_pt_tape_u8 = bench_gbps(tw_b.len(), || {
        let mut acc = 0u64;
        parse_tape_bytes_into(tw_b, &mut scratch, &mut tape).unwrap();
        if let Some(arr) = tape.root().get("statuses") {
            for t in arr.array_iter() {
                acc = acc
                    .wrapping_add(
                        t.get("created_at")
                            .and_then(|v| v.as_str())
                            .map_or(0, |s| s.len() as u64),
                    )
                    .wrapping_add(t.get("id").and_then(|v| v.as_u64()).unwrap_or(0))
                    .wrapping_add(
                        t.get("text")
                            .and_then(|v| v.as_str())
                            .map_or(0, |s| s.len() as u64),
                    )
                    .wrapping_add(
                        t.get("in_reply_to_status_id")
                            .and_then(|v| v.as_u64())
                            .unwrap_or(0),
                    )
                    .wrapping_add(t.get("retweet_count").and_then(|v| v.as_u64()).unwrap_or(0))
                    .wrapping_add(
                        t.get("favorite_count")
                            .and_then(|v| v.as_u64())
                            .unwrap_or(0),
                    );
                if let Some(u) = t.get("user") {
                    acc = acc
                        .wrapping_add(u.get("id").and_then(|v| v.as_u64()).unwrap_or(0))
                        .wrapping_add(
                            u.get("screen_name")
                                .and_then(|v| v.as_str())
                                .map_or(0, |s| s.len() as u64),
                        );
                }
            }
        }
        black_box(acc);
    });
    println!(
        "Q4|partial_tweets|cnt={}|chk={}|tok_u8={:6.2}|tok_str={:6.2}|lazy_u8={:6.2}|lazy_str={:6.2}|tape_u8={:6.2}",
        pt_cnt, pt_chk, g_pt_tok_u8, g_pt_tok_str, g_pt_lazy_u8, g_pt_lazy_str, g_pt_tape_u8
    );

    // 4.5 JSON Pointer lookup
    let (mut ptr_tw, mut ptr_citm) = (String::new(), String::new());
    let mut run_ptr_lazy = |b: &[u8], trust_utf8: bool, ptr: &str, dst: &mut String| {
        let mut od = open_lazy(b, trust_utf8, &mut od_sc);
        let v = od.root().unwrap().at_pointer(ptr).unwrap();
        *dst = v.as_str().unwrap().unwrap().into_owned();
        od.into_scratch(&mut od_sc);
        black_box(dst.len());
    };
    let g_ptrtw_lazy_u8 = bench_gbps(tw_b.len(), || {
        run_ptr_lazy(tw_b, false, "/statuses/99/user/screen_name", &mut ptr_tw)
    });
    let g_ptrtw_lazy_str = bench_gbps(tw_b.len(), || {
        run_ptr_lazy(
            tw_s.as_bytes(),
            true,
            "/statuses/99/user/screen_name",
            &mut ptr_tw,
        )
    });
    let g_ptrcitm_lazy_u8 = bench_gbps(citm_b.len(), || {
        run_ptr_lazy(citm_b, false, "/areaNames/205706005", &mut ptr_citm)
    });
    let g_ptrcitm_lazy_str = bench_gbps(citm_b.len(), || {
        run_ptr_lazy(
            citm_s.as_bytes(),
            true,
            "/areaNames/205706005",
            &mut ptr_citm,
        )
    });

    let (mut tok_tw_chk, mut tok_citm_chk) = (String::new(), String::new());
    let mut run_ptr_tok = |b: &[u8], trust_utf8: bool, ptr: &str, chk: &mut String| {
        with_tok(b, trust_utf8, &mut od_sc, |od| {
            let v = od.at_pointer(ptr)?.as_str_in(&mut sbuf)?.unwrap_or("");
            if chk.is_empty() {
                *chk = v.to_owned();
            }
            black_box(v.len());
            Ok(())
        });
    };
    let g_ptrtw_tok_u8 = bench_gbps(tw_b.len(), || {
        run_ptr_tok(
            tw_b,
            false,
            "/statuses/99/user/screen_name",
            &mut tok_tw_chk,
        )
    });
    let g_ptrtw_tok_str = bench_gbps(tw_b.len(), || {
        run_ptr_tok(
            tw_s.as_bytes(),
            true,
            "/statuses/99/user/screen_name",
            &mut tok_tw_chk,
        )
    });
    let g_ptrcitm_tok_u8 = bench_gbps(citm_b.len(), || {
        run_ptr_tok(citm_b, false, "/areaNames/205706005", &mut tok_citm_chk)
    });
    let g_ptrcitm_tok_str = bench_gbps(citm_b.len(), || {
        run_ptr_tok(
            citm_s.as_bytes(),
            true,
            "/areaNames/205706005",
            &mut tok_citm_chk,
        )
    });
    assert_eq!(tok_tw_chk, ptr_tw);
    assert_eq!(tok_citm_chk, ptr_citm);
    println!(
        "Q4|at_pointer|tw_sn={}|citm={}|tw_lazy_u8={:6.2}|citm_lazy_u8={:6.2}|tw_tok_u8={:6.2}|citm_tok_u8={:6.2}|tw_lazy_str={:6.2}|citm_lazy_str={:6.2}|tw_tok_str={:6.2}|citm_tok_str={:6.2}",
        ptr_tw,
        ptr_citm,
        g_ptrtw_lazy_u8,
        g_ptrcitm_lazy_u8,
        g_ptrtw_tok_u8,
        g_ptrcitm_tok_u8,
        g_ptrtw_lazy_str,
        g_ptrcitm_lazy_str,
        g_ptrtw_tok_str,
        g_ptrcitm_tok_str
    );

    // 4.6 canada coordinates sum (both generic array iteration and specialized for_each_f64_pair)
    let (mut can_pts, mut can_sum) = (0usize, 0.0f64);
    let g_can_lazy_u8 = bench_gbps(can_b.len(), || {
        let (p, sm) = run_can_lazy_impl(can_b, false, &mut od_sc);
        can_pts = p;
        can_sum = sm;
    });
    let g_can_lazy_str = bench_gbps(can_b.len(), || {
        let (p, sm) = run_can_lazy_impl(can_s.as_bytes(), true, &mut od_sc);
        can_pts = p;
        can_sum = sm;
    });
    let (mut tok_gen_pts, mut tok_gen_sum) = (0usize, 0.0f64);
    let g_can_tok_gen_u8 = bench_gbps(can_b.len(), || {
        let (p, sm) = run_can_tok_impl(can_b, false, &mut od_sc, false);
        tok_gen_pts = p;
        tok_gen_sum = sm;
    });
    let g_can_tok_gen_str = bench_gbps(can_b.len(), || {
        let (p, sm) = run_can_tok_impl(can_s.as_bytes(), true, &mut od_sc, false);
        tok_gen_pts = p;
        tok_gen_sum = sm;
    });
    assert_eq!(tok_gen_pts, can_pts);
    assert!((tok_gen_sum - can_sum).abs() < 1e-6);

    let (mut tok_pair_pts, mut tok_pair_sum) = (0usize, 0.0f64);
    let g_can_tok_pair_u8 = bench_gbps(can_b.len(), || {
        let (p, sm) = run_can_tok_impl(can_b, false, &mut od_sc, true);
        tok_pair_pts = p;
        tok_pair_sum = sm;
    });
    let g_can_tok_pair_str = bench_gbps(can_b.len(), || {
        let (p, sm) = run_can_tok_impl(can_s.as_bytes(), true, &mut od_sc, true);
        tok_pair_pts = p;
        tok_pair_sum = sm;
    });
    assert_eq!(tok_pair_pts, can_pts);
    assert!((tok_pair_sum - can_sum).abs() < 1e-6);

    let g_can_tape_u8 = bench_gbps(can_b.len(), || {
        let mut s = 0.0f64;
        parse_tape_bytes_into(can_b, &mut scratch, &mut tape).unwrap();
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
        "Q4|canada_coords|pts={}|sum={:.3}|tok_gen_u8={:6.2}|tok_gen_str={:6.2}|tok_pair_u8={:6.2}|tok_pair_str={:6.2}|lazy_u8={:6.2}|lazy_str={:6.2}|tape_u8={:6.2}",
        can_pts,
        can_sum,
        g_can_tok_gen_u8,
        g_can_tok_gen_str,
        g_can_tok_pair_u8,
        g_can_tok_pair_str,
        g_can_lazy_u8,
        g_can_lazy_str,
        g_can_tape_u8
    );

    println!(
        "\n[SUITE 5] Multi-Document NDJSON (Separated: Full Parser vs Tesla Prefilter vs Venturi Columnar)"
    );
    let amz_one = std::fs::read(ex_dir.join("amazon_cellphones.ndjson")).unwrap();
    let mut amz_bytes = Vec::with_capacity(amz_one.len() * 100 + 64);
    for _ in 0..100 {
        amz_bytes.extend_from_slice(&amz_one);
    }
    let amz_b = amz_bytes.as_slice();
    let amz_s = validate_utf8(amz_b);
    let amz_chunks = split_ndjson_chunks(amz_b, (nthr * 4).max(1));
    let amz_locals: Vec<Mutex<AmzMap>> = (0..nthr)
        .map(|_| Mutex::new(AmzMap::with_capacity_and_hasher(32, Default::default())))
        .collect();

    let (mut amz_brands, mut amz_rev) = (0usize, 0u64);
    let g_amz_lazy_1t_u8 = bench_gbps(amz_b.len(), || {
        let mut mp = AmzMap::with_capacity_and_hasher(32, Default::default());
        for_each_ndjson_lazy_batch_bytes(amz_b, &mut od_sc, |doc| {
            fold_amz_doc_lazy(doc, &mut mp)?;
            Ok(true)
        })
        .unwrap();
        amz_brands = mp.len();
        amz_rev = mp.values().map(|v| v.1).sum();
        black_box(amz_rev);
    });
    let mut run_amz_tok_1t_u8 = |b: &[u8]| {
        let mut mp = AmzMap::with_capacity_and_hasher(32, Default::default());
        fold_amz_chunk_tok_bytes(b, &mut od_sc, &mut sbuf, &mut mp).unwrap();
        let rev: u64 = mp.values().map(|v| v.1).sum();
        black_box(rev);
        (mp.len(), rev)
    };
    let (tok_b, tok_r) = run_amz_tok_1t_u8(amz_b);
    assert_eq!((tok_b, tok_r), (amz_brands, amz_rev));
    let g_amz_tok_1t_u8 = bench_gbps(amz_b.len(), || {
        run_amz_tok_1t_u8(amz_b);
    });
    let g_amz_tok_1t_str = bench_gbps(amz_b.len(), || {
        let mut mp = AmzMap::with_capacity_and_hasher(32, Default::default());
        fold_amz_chunk_tok(amz_s, &mut od_sc, &mut sbuf, &mut mp).unwrap();
        black_box(mp.values().map(|v| v.1).sum::<u64>());
    });

    let run_amz_pool_mt = |use_token: bool| -> (usize, u64) {
        for lm in &amz_locals {
            lm.lock().unwrap().clear();
        }
        global_pool().scope_units(amz_chunks.len(), 2, &|wid, tid| {
            let (s_idx, e_idx) = amz_chunks[tid];
            let chunk = &amz_b[s_idx..e_idx];
            let mut mp = amz_locals[wid].lock().unwrap();
            TLS_SCRATCH.with(|sc_cell| {
                let mut sc = sc_cell.borrow_mut();
                if use_token {
                    TLS_SBUF.with(|sb_cell| {
                        let mut local_sbuf = sb_cell.borrow_mut();
                        fold_amz_chunk_tok_bytes(chunk, &mut sc, &mut local_sbuf, &mut mp).unwrap();
                    });
                } else {
                    for_each_ndjson_lazy_batch_bytes(chunk, &mut sc, |doc| {
                        fold_amz_doc_lazy(doc, &mut mp)?;
                        Ok(true)
                    })
                    .unwrap();
                }
            });
        });
        let mut merged = AmzMap::with_capacity_and_hasher(32, Default::default());
        for lm in &amz_locals {
            let mp = lm.lock().unwrap();
            for (k, &(wsum, rcnt)) in mp.iter() {
                if let Some(e) = merged.get_mut(k.as_str()) {
                    e.0 += wsum;
                    e.1 += rcnt;
                } else {
                    merged.insert(k.clone(), (wsum, rcnt));
                }
            }
        }
        (merged.len(), merged.values().map(|v| v.1).sum())
    };
    assert_eq!(run_amz_pool_mt(true), (amz_brands, amz_rev));
    assert_eq!(run_amz_pool_mt(false), (amz_brands, amz_rev));
    let g_amz_tok_pool_mt_u8 = bench_gbps(amz_b.len(), || {
        black_box(run_amz_pool_mt(true));
    });
    let g_amz_lazy_pool_mt_u8 = bench_gbps(amz_b.len(), || {
        black_box(run_amz_pool_mt(false));
    });
    println!(
        "N5_PARSER|amazon_cellphones_100x|bytes={}|brands={}|rev={}|tok_1t_u8={:6.2}|lazy_1t_u8={:6.2}|tok_pool_mt_u8={:6.2}|lazy_pool_mt_u8={:6.2}|tok_1t_str={:6.2}",
        amz_b.len(),
        amz_brands,
        amz_rev,
        g_amz_tok_1t_u8,
        g_amz_lazy_1t_u8,
        g_amz_tok_pool_mt_u8,
        g_amz_lazy_pool_mt_u8,
        g_amz_tok_1t_str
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
    let nd_b = nd400.as_bytes();
    let nd_fnv = fnv1a(nd_b);
    let nd_chunks = split_ndjson_chunks(nd_b, nthr);
    let nd_sum_slots: Vec<Mutex<i64>> = (0..nd_chunks.len()).map(|_| Mutex::new(0)).collect();
    let nd_id_slots: Vec<Mutex<Vec<u64>>> = (0..nd_chunks.len())
        .map(|_| Mutex::new(Vec::with_capacity(512)))
        .collect();

    let plan_lat = ProjectionPlan::compile(&[ColSpec {
        pointer: "/latency_us",
        kind: ColKind::I64,
    }])
    .unwrap();
    let cfg_proj = ProjectorConfig {
        unique_keys_early_exit: true,
        ..ProjectorConfig::default()
    };

    // Category A: Full JSON Parse of every line (&[u8] single-pass fused UTF-8 validation, no byte prefilter)
    let mut sum_all = 0i64;
    let g_nd_tape_1t_u8 = bench_gbps(nd_b.len(), || {
        let mut s = 0i64;
        for_each_ndjson_tape_batch_bytes(nd_b, &mut scratch, &mut tape, |tp| {
            s += tp
                .root()
                .get("latency_us")
                .and_then(|v| v.as_i64())
                .unwrap_or(0);
        })
        .unwrap();
        sum_all = s;
        black_box(s);
    });
    let mut tok_sum_all = 0i64;
    let g_nd_tok_1t_u8 = bench_gbps(nd_b.len(), || {
        let mut s = 0i64;
        for_each_ndjson_token_batch_bytes(nd_b, &mut od_sc, |doc| {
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

    let run_nd_all_pool_mt = || -> i64 {
        global_pool().scope_units(nd_chunks.len(), 2, &|_, tid| {
            let (s_idx, e_idx) = nd_chunks[tid];
            let chunk = &nd_b[s_idx..e_idx];
            let mut acc = 0i64;
            TLS_SCRATCH.with(|sc_cell| {
                let mut sc = sc_cell.borrow_mut();
                for_each_ndjson_token_batch_bytes(chunk, &mut sc, |doc| {
                    if let Some(v) = doc.object()?.find_field("latency_us")?.as_i64()? {
                        acc += v;
                    }
                    Ok(true)
                })
                .unwrap();
            });
            *nd_sum_slots[tid].lock().unwrap() = acc;
        });
        nd_sum_slots.iter().map(|m| *m.lock().unwrap()).sum()
    };
    assert_eq!(run_nd_all_pool_mt(), sum_all);
    let g_nd_tok_pool_mt_u8 = bench_gbps(nd_b.len(), || {
        black_box(run_nd_all_pool_mt());
    });

    let run_venturi_mt_u8 = || -> i64 {
        project_ndjson_par_bytes(nd_b, &plan_lat, &cfg_proj, |b| {
            b.i64_slice(0).unwrap().iter().copied().sum::<i64>()
        })
        .unwrap()
        .into_iter()
        .sum()
    };
    assert_eq!(run_venturi_mt_u8(), sum_all);
    let g_nd_venturi_mt_u8 = bench_gbps(nd_b.len(), || {
        black_box(run_venturi_mt_u8());
    });

    // Selective 0.5% status=="error" -> collect id (full parse of every line)
    let mut err_ids_1t = Vec::with_capacity(2048);
    let mut err_cnt = 0usize;
    let mut err_id_sum = 0u64;
    let g_nd_sel_tok_1t_u8 = bench_gbps(nd_b.len(), || {
        err_ids_1t.clear();
        for_each_ndjson_token_batch_bytes(nd_b, &mut od_sc, |doc| {
            let mut obj = doc.object()?;
            let id = obj.find_field("id")?.as_u64()?.unwrap_or(0);
            if obj.find_field("status")?.as_str_in(&mut sbuf)? == Some("error") {
                err_ids_1t.push(id);
            }
            Ok(true)
        })
        .unwrap();
        err_cnt = err_ids_1t.len();
        err_id_sum = err_ids_1t.iter().sum();
        black_box((err_cnt, err_id_sum));
    });
    let run_nd_sel_tok_mt = || -> (usize, u64) {
        global_pool().scope_units(nd_chunks.len(), 2, &|_, tid| {
            let (s_idx, e_idx) = nd_chunks[tid];
            let chunk = &nd_b[s_idx..e_idx];
            let mut ids = nd_id_slots[tid].lock().unwrap();
            ids.clear();
            TLS_SCRATCH.with(|sc_cell| {
                TLS_SBUF.with(|sb_cell| {
                    let mut sc = sc_cell.borrow_mut();
                    let mut local_sbuf = sb_cell.borrow_mut();
                    for_each_ndjson_token_batch_bytes(chunk, &mut sc, |doc| {
                        let mut obj = doc.object()?;
                        let id = obj.find_field("id")?.as_u64()?.unwrap_or(0);
                        if obj.find_field("status")?.as_str_in(&mut local_sbuf)? == Some("error") {
                            ids.push(id);
                        }
                        Ok(true)
                    })
                    .unwrap();
                });
            });
        });
        let mut cnt = 0usize;
        let mut sum = 0u64;
        for slot in &nd_id_slots {
            let g = slot.lock().unwrap();
            cnt += g.len();
            sum += g.iter().sum::<u64>();
        }
        (cnt, sum)
    };
    assert_eq!(run_nd_sel_tok_mt(), (err_cnt, err_id_sum));
    let g_nd_sel_tok_mt_u8 = bench_gbps(nd_b.len(), || {
        black_box(run_nd_sel_tok_mt());
    });

    // Selective agg: status=="error" && latency_us > 5000 -> sum latency_us (full parse of every line)
    let mut filt_sum = 0i64;
    let g_nd_agg_tok_1t_u8 = bench_gbps(nd_b.len(), || {
        let mut acc = 0i64;
        for_each_ndjson_token_batch_bytes(nd_b, &mut od_sc, |doc| {
            let mut obj = doc.object()?;
            if obj.find_field("status")?.as_str_in(&mut sbuf)? == Some("error")
                && let Some(lat) = obj.find_field("latency_us")?.as_i64()?
                && lat > 5000
            {
                acc += lat;
            }
            Ok(true)
        })
        .unwrap();
        filt_sum = acc;
        black_box(acc);
    });
    let run_nd_agg_tok_mt = || -> i64 {
        global_pool().scope_units(nd_chunks.len(), 2, &|_, tid| {
            let (s_idx, e_idx) = nd_chunks[tid];
            let chunk = &nd_b[s_idx..e_idx];
            let mut acc = 0i64;
            TLS_SCRATCH.with(|sc_cell| {
                TLS_SBUF.with(|sb_cell| {
                    let mut sc = sc_cell.borrow_mut();
                    let mut local_sbuf = sb_cell.borrow_mut();
                    for_each_ndjson_token_batch_bytes(chunk, &mut sc, |doc| {
                        let mut obj = doc.object()?;
                        if obj.find_field("status")?.as_str_in(&mut local_sbuf)? == Some("error")
                            && let Some(lat) = obj.find_field("latency_us")?.as_i64()?
                            && lat > 5000
                        {
                            acc += lat;
                        }
                        Ok(true)
                    })
                    .unwrap();
                });
            });
            *nd_sum_slots[tid].lock().unwrap() = acc;
        });
        nd_sum_slots.iter().map(|m| *m.lock().unwrap()).sum()
    };
    assert_eq!(run_nd_agg_tok_mt(), filt_sum);
    let g_nd_agg_tok_mt_u8 = bench_gbps(nd_b.len(), || {
        black_box(run_nd_agg_tok_mt());
    });

    // Category B: Tesla (streaming NibblePrefilter + JsonMask, and indexed .tvj PackStore)
    let pf_err = NibblePrefilter::new(br#""status":"error""#).unwrap();
    let pf_nvme = NibblePrefilter::new(b"nvme0").unwrap();
    let mask_err = JsonMask::literal(br#""status":"error""#).unwrap();
    let q_err_512 = build_query512(r#""status":"error""#).unwrap();
    let ch_err_id = KeyChoker::new(&["status", "id"]);
    let ch_err_lat = KeyChoker::new(&["status", "latency_us"]);

    {
        let nib_ids = scan_ndjson_slice(&nd400, Some(&pf_err), |line, sc| {
            extract_err_id_strict(line, &ch_err_id, sc)
        });
        assert_eq!(nib_ids.len(), err_cnt);
        assert_eq!(nib_ids.iter().sum::<u64>(), err_id_sum);
    }
    let g_nd_nib_1t = bench_gbps(nd_b.len(), || {
        let v = scan_ndjson_slice(&nd400, Some(&pf_err), |line, sc| {
            extract_err_id_strict(line, &ch_err_id, sc)
        });
        black_box(v.len());
    });

    let run_sel_strict = || -> Vec<u64> {
        scan_ndjson_mask_slice_par(&nd400, &mask_err, |line, _ci, sc| {
            extract_err_id_strict(line, &ch_err_id, sc)
        })
    };
    let run_sel_fast = || -> Vec<u64> {
        scan_ndjson_mask_slice_par(&nd400, &mask_err, |line, _ci, _sc| {
            extract_u64_after_key(line.as_bytes(), br#""id":"#)
        })
    };
    let pre_ids = run_sel_strict();
    assert_eq!(pre_ids.len(), err_cnt);
    assert_eq!(pre_ids.iter().sum::<u64>(), err_id_sum);
    assert_eq!(run_sel_fast().into_iter().sum::<u64>(), err_id_sum);
    let g_nd_sel_strict_mt = bench_gbps(nd_b.len(), || {
        black_box(run_sel_strict().len());
    });
    let g_nd_sel_fast_mt = bench_gbps(nd_b.len(), || {
        black_box(run_sel_fast().len());
    });

    let run_agg_strict = || -> i64 {
        scan_ndjson_mask_slice_par(&nd400, &mask_err, |line, _ci, sc| {
            let mut od = LazyOndemand::from_scratch(line, sc).ok()?;
            let (mut is_err, mut lat) = (false, None);
            let _ = od
                .root()
                .ok()?
                .object_entries_choked(&ch_err_lat, |slot, _, v| {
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
    assert_eq!(run_agg_strict(), filt_sum);
    assert_eq!(run_agg_fast(), filt_sum);
    let g_nd_agg_strict_mt = bench_gbps(nd_b.len(), || {
        black_box(run_agg_strict());
    });
    let g_nd_agg_fast_mt = bench_gbps(nd_b.len(), || {
        black_box(run_agg_fast());
    });

    // Tesla .tvj PackStore (Block-64K & Clustered-64K with explicit build cost)
    let t_blk = Instant::now();
    let block_store = {
        let mut pb = PackBuilder::new();
        pb.add_ndjson_blocks(nd_b, DEFAULT_BLOCK_BYTES);
        pb.finish()
    };
    let block_build_ms = t_blk.elapsed().as_secs_f64() * 1000.0;
    let (blk_ids, blk_stats) = block_store
        .block_query(Some(&q_err_512), Some(&mask_err), |line, _, _, sc| {
            extract_err_id_strict(line, &ch_err_id, sc)
        })
        .unwrap();
    assert_eq!(blk_ids.len(), err_cnt);
    assert_eq!(blk_ids.iter().sum::<u64>(), err_id_sum);
    let block_read_pct = 100.0 * (blk_stats.bytes_read as f64) / (nd_b.len() as f64);
    let g_nd_block_q = bench_gbps(nd_b.len(), || {
        let (ids, _) = block_store
            .block_query(Some(&q_err_512), Some(&mask_err), |line, _, _, sc| {
                extract_err_id_strict(line, &ch_err_id, sc)
            })
            .unwrap();
        black_box(ids.len());
    });

    let t_cl = Instant::now();
    let clust_store = {
        let mut pb = PackBuilder::new();
        pb.add_ndjson_clustered(nd_b, DEFAULT_BLOCK_BYTES, |line| {
            if pf_err.matches(line) {
                2u8
            } else if pf_nvme.matches(line) {
                1u8
            } else {
                0u8
            }
        });
        pb.finish()
    };
    let clust_build_ms = t_cl.elapsed().as_secs_f64() * 1000.0;
    let (cl_ids, cl_stats) = clust_store
        .block_query(Some(&q_err_512), Some(&mask_err), |line, _, _, sc| {
            extract_err_id_strict(line, &ch_err_id, sc)
        })
        .unwrap();
    assert_eq!(cl_ids.len(), err_cnt);
    assert_eq!(cl_ids.iter().sum::<u64>(), err_id_sum);
    let clust_read_pct = 100.0 * (cl_stats.bytes_read as f64) / (nd_b.len() as f64);
    let g_nd_clust_q = bench_gbps(nd_b.len(), || {
        let (ids, _) = clust_store
            .block_query(Some(&q_err_512), Some(&mask_err), |line, _, _, sc| {
                extract_err_id_strict(line, &ch_err_id, sc)
            })
            .unwrap();
        black_box(ids.len());
    });

    // Category C: VenturiStore Tier 2 pre-ingested columnar store (measure ingest cost explicitly!)
    let mut vstore = VenturiStore::new();
    let t_ing = Instant::now();
    vstore.ingest_ndjson(&nd400).unwrap();
    let ingest_ms = t_ing.elapsed().as_secs_f64() * 1000.0;
    let ingest_gbps = (nd_b.len() as f64 / 1e9) / (ingest_ms / 1000.0);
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
    let g_nd_t2_sel = bench_gbps(nd_b.len(), || {
        let (res, _) = vstore
            .query()
            .where_dict_eq("/status", "error")
            .collect_u64("/id")
            .unwrap();
        black_box(res.len());
    });
    let g_nd_t2_agg = bench_gbps(nd_b.len(), || {
        let (res, _) = vstore
            .query()
            .where_dict_eq("/status", "error")
            .where_i64_gt("/latency_us", 5000)
            .sum_i64("/latency_us")
            .unwrap();
        black_box(res);
    });

    // Category D: Tesla-Venturi Hybrid (status=="ok" && msg.contains("nvme0") -> SUM(/latency_us))
    // 1) Pure Parser (&[u8] UTF-8 validated, 1T & MT pool — exact parity with simdjson hyb_1t/hyb_pool_mt)
    let mut hyb_cnt = 0usize;
    let mut hyb_sum = 0i64;
    let g_hyb_tok_1t_u8 = bench_gbps(nd_b.len(), || {
        let (mut cnt, mut acc) = (0usize, 0i64);
        for_each_ndjson_token_batch_bytes(nd_b, &mut od_sc, |doc| {
            let mut obj = doc.object()?;
            let is_ok = obj.find_field("status")?.as_str_in(&mut sbuf)? == Some("ok");
            let lat = obj.find_field("latency_us")?.as_i64()?.unwrap_or(0);
            let has_nvme = obj
                .find_field("msg")?
                .as_str_in(&mut sbuf)?
                .is_some_and(|m| m.contains("nvme0"));
            if is_ok && has_nvme {
                acc += lat;
                cnt += 1;
            }
            Ok(true)
        })
        .unwrap();
        hyb_cnt = cnt;
        hyb_sum = acc;
        black_box((cnt, acc));
    });
    let nd_hyb_slots: Vec<Mutex<(usize, i64)>> =
        (0..nd_chunks.len()).map(|_| Mutex::new((0, 0))).collect();
    let run_hyb_tok_mt = || -> (usize, i64) {
        global_pool().scope_units(nd_chunks.len(), 2, &|_, tid| {
            let (s_idx, e_idx) = nd_chunks[tid];
            let chunk = &nd_b[s_idx..e_idx];
            let (mut cnt, mut acc) = (0usize, 0i64);
            TLS_SCRATCH.with(|sc_cell| {
                TLS_SBUF.with(|sb_cell| {
                    let mut sc = sc_cell.borrow_mut();
                    let mut local_sbuf = sb_cell.borrow_mut();
                    for_each_ndjson_token_batch_bytes(chunk, &mut sc, |doc| {
                        let mut obj = doc.object()?;
                        let is_ok =
                            obj.find_field("status")?.as_str_in(&mut local_sbuf)? == Some("ok");
                        let lat = obj.find_field("latency_us")?.as_i64()?.unwrap_or(0);
                        let has_nvme = obj
                            .find_field("msg")?
                            .as_str_in(&mut local_sbuf)?
                            .is_some_and(|m| m.contains("nvme0"));
                        if is_ok && has_nvme {
                            acc += lat;
                            cnt += 1;
                        }
                        Ok(true)
                    })
                    .unwrap();
                });
            });
            *nd_hyb_slots[tid].lock().unwrap() = (cnt, acc);
        });
        nd_hyb_slots.iter().fold((0, 0), |(c, s), m| {
            let (lc, ls) = *m.lock().unwrap();
            (c + lc, s + ls)
        })
    };
    assert_eq!(run_hyb_tok_mt(), (hyb_cnt, hyb_sum));
    let g_hyb_tok_mt_u8 = bench_gbps(nd_b.len(), || {
        black_box(run_hyb_tok_mt());
    });

    // 2) Tesla streaming (JsonMask literal "nvme0" + LazyOndemand exact verification)
    let mask_nvme = JsonMask::literal(b"nvme0").unwrap();
    let sigs_nvme = build_query512_any(&["nvme0"]).unwrap();
    let ch_hyb = KeyChoker::new(&["status", "latency_us", "msg"]);
    let run_hyb_tesla = || -> i64 {
        scan_ndjson_mask_slice_par(&nd400, &mask_nvme, |line, _ci, sc| {
            let mut od = LazyOndemand::from_scratch(line, sc).ok()?;
            let (mut is_ok, mut lat, mut has_nvme) = (false, None, false);
            let _ = od
                .root()
                .ok()?
                .object_entries_choked(&ch_hyb, |slot, _, v| {
                    match slot {
                        0 => {
                            is_ok = v.as_str()?.as_deref() == Some("ok");
                            if !is_ok {
                                return Ok(false);
                            }
                        }
                        1 => lat = v.as_i64()?,
                        _ => {
                            has_nvme = v.as_str()?.is_some_and(|m| m.contains("nvme0"));
                            if !has_nvme {
                                return Ok(false);
                            }
                        }
                    }
                    Ok(true)
                });
            od.into_scratch(sc);
            (is_ok && has_nvme).then_some(lat).flatten()
        })
        .into_iter()
        .sum()
    };
    assert_eq!(run_hyb_tesla(), hyb_sum);
    let g_hyb_tesla_mt = bench_gbps(nd_b.len(), || {
        black_box(run_hyb_tesla());
    });

    // 3) Tesla-Venturi Hybrid: Venturi DictStr column /status + Tesla JsonSig512/JsonMask on /msg
    let (tv_sum, tv_stats) = vstore
        .query()
        .where_dict_eq("/status", "ok")
        .where_raw_contains("/msg", sigs_nvme.clone(), Some(mask_nvme.clone()))
        .sum_i64("/latency_us")
        .unwrap();
    assert_eq!(tv_sum, hyb_sum);
    let hyb_tv_read_pct = 100.0 * (tv_stats.bytes_read as f64) / (nd_b.len() as f64);
    let g_hyb_tv_store = bench_gbps(nd_b.len(), || {
        let (res, _) = vstore
            .query()
            .where_dict_eq("/status", "ok")
            .where_raw_contains("/msg", sigs_nvme.clone(), Some(mask_nvme.clone()))
            .sum_i64("/latency_us")
            .unwrap();
        black_box(res);
    });

    // 4) Tesla-Venturi Lazy Cracking (open_lazy cracks only /status, /msg, /latency_us on first query)
    let mut lazy_vstore = VenturiStore::open_lazy(nd_b.to_vec());
    let t_lz0 = Instant::now();
    let (lz_first_sum, _) = lazy_vstore
        .query_lazy()
        .where_dict_eq("/status", "ok")
        .where_raw_contains("/msg", sigs_nvme.clone(), Some(mask_nvme.clone()))
        .sum_i64("/latency_us")
        .unwrap();
    let hyb_tv_lazy_first_ms = t_lz0.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(lz_first_sum, hyb_sum);
    let g_hyb_tv_lazy = bench_gbps(nd_b.len(), || {
        let (res, _) = lazy_vstore
            .query_lazy()
            .where_dict_eq("/status", "ok")
            .where_raw_contains("/msg", sigs_nvme.clone(), Some(mask_nvme.clone()))
            .sum_i64("/latency_us")
            .unwrap();
        black_box(res);
    });

    // 5) Unified AdaptiveQuery (Rule 0 JSONC + Rule 2 64-line pilot selectivity calibration)
    let plan_adap_dense = ProjectionPlan::compile(&[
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
    let plan_adap_sel = ProjectionPlan::compile(&[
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
    let plan_adap_hyb = ProjectionPlan::compile(&[
        ColSpec {
            pointer: "/status",
            kind: ColKind::DictStr,
        },
        ColSpec {
            pointer: "/msg",
            kind: ColKind::RawStr,
        },
        ColSpec {
            pointer: "/latency_us",
            kind: ColKind::I64,
        },
    ])
    .unwrap();
    let q_adap_dense = AdaptiveQuery::new(&plan_adap_dense).where_str_eq("/status", "ok");
    let q_adap_sparse = AdaptiveQuery::new(&plan_adap_sel).where_str_eq("/status", "error");
    let q_adap_hyb = AdaptiveQuery::new(&plan_adap_hyb)
        .where_str_eq("/status", "ok")
        .where_str_contains("/msg", "nvme0");
    let (_, st_d) = q_adap_dense
        .execute_par_bytes(nd_b, |b, sel| b.sum_i64(1, sel))
        .unwrap();
    assert_eq!(st_d.route, Some(EngineRoute::VenturiLaminar));
    let (s_ids, st_s) = q_adap_sparse
        .execute_par_bytes(nd_b, |b, sel| b.sum_u64(1, sel))
        .unwrap();
    assert_eq!(st_s.route, Some(EngineRoute::TeslaDiode { predicate_idx: 0 }));
    assert_eq!(s_ids.into_iter().sum::<u64>(), err_id_sum);
    let (h_sums, st_h) = q_adap_hyb
        .execute_par_bytes(nd_b, |b, sel| b.sum_i64(2, sel))
        .unwrap();
    assert_eq!(st_h.route, Some(EngineRoute::TeslaDiode { predicate_idx: 1 }));
    assert_eq!(h_sums.into_iter().sum::<i64>(), hyb_sum);

    let g_adap_dense_mt = bench_gbps(nd_b.len(), || {
        let (v, _) = q_adap_dense
            .execute_par_bytes(nd_b, |b, sel| b.sum_i64(1, sel))
            .unwrap();
        black_box(v.into_iter().sum::<i64>());
    });
    let g_adap_sparse_mt = bench_gbps(nd_b.len(), || {
        let (v, _) = q_adap_sparse
            .execute_par_bytes(nd_b, |b, sel| b.sum_u64(1, sel))
            .unwrap();
        black_box(v.into_iter().sum::<u64>());
    });
    let g_adap_hyb_mt = bench_gbps(nd_b.len(), || {
        let (v, _) = q_adap_hyb
            .execute_par_bytes(nd_b, |b, sel| b.sum_i64(2, sel))
            .unwrap();
        black_box(v.into_iter().sum::<i64>());
    });

    // 1T baselines for Venturi Tier 1, Tesla streaming & AdaptiveQuery
    set_global_threads(1);
    let g_nd_venturi_1t_u8 = bench_gbps(nd_b.len(), || {
        let sum: i64 = project_ndjson_par_bytes(nd_b, &plan_lat, &cfg_proj, |b| {
            b.i64_slice(0).unwrap().iter().copied().sum::<i64>()
        })
        .unwrap()
        .into_iter()
        .sum();
        black_box(sum);
    });
    let g_nd_sel_strict_1t = bench_gbps(nd_b.len(), || {
        black_box(run_sel_strict().len());
    });
    let g_nd_agg_strict_1t = bench_gbps(nd_b.len(), || {
        black_box(run_agg_strict());
    });
    let g_hyb_tesla_1t = bench_gbps(nd_b.len(), || {
        black_box(run_hyb_tesla());
    });
    let g_adap_dense_1t = bench_gbps(nd_b.len(), || {
        let mut s = 0i64;
        let _ = q_adap_dense
            .execute_bytes(nd_b, |b, sel| s += b.sum_i64(1, sel))
            .unwrap();
        black_box(s);
    });
    let g_adap_sparse_1t = bench_gbps(nd_b.len(), || {
        let mut s = 0u64;
        let _ = q_adap_sparse
            .execute_bytes(nd_b, |b, sel| s += b.sum_u64(1, sel))
            .unwrap();
        black_box(s);
    });
    let g_adap_hyb_1t = bench_gbps(nd_b.len(), || {
        let mut s = 0i64;
        let _ = q_adap_hyb
            .execute_bytes(nd_b, |b, sel| s += b.sum_i64(2, sel))
            .unwrap();
        black_box(s);
    });

    println!(
        "N5_PARSER|ndjson_400k|bytes={}|fnv={}|sum_all={}|err_cnt={}|err_id_sum={}|filt_sum={}|all_tok_1t_u8={:6.2}|all_tape_1t_u8={:6.2}|all_tok_pool_mt_u8={:6.2}|all_venturi_1t_u8={:6.2}|all_venturi_mt_u8={:6.2}|sel_tok_1t_u8={:6.2}|sel_tok_mt_u8={:6.2}|agg_tok_1t_u8={:6.2}|agg_tok_mt_u8={:6.2}",
        nd_b.len(),
        nd_fnv,
        sum_all,
        err_cnt,
        err_id_sum,
        filt_sum,
        g_nd_tok_1t_u8,
        g_nd_tape_1t_u8,
        g_nd_tok_pool_mt_u8,
        g_nd_venturi_1t_u8,
        g_nd_venturi_mt_u8,
        g_nd_sel_tok_1t_u8,
        g_nd_sel_tok_mt_u8,
        g_nd_agg_tok_1t_u8,
        g_nd_agg_tok_mt_u8
    );
    println!(
        "N5_TESLA_STREAM|ndjson_400k|nib_1t={:6.2}|sel_strict_1t={:6.2}|sel_strict_mt={:6.2}|sel_fast_mt={:6.2}|agg_strict_1t={:6.2}|agg_strict_mt={:6.2}|agg_fast_mt={:6.2}",
        g_nd_nib_1t,
        g_nd_sel_strict_1t,
        g_nd_sel_strict_mt,
        g_nd_sel_fast_mt,
        g_nd_agg_strict_1t,
        g_nd_agg_strict_mt,
        g_nd_agg_fast_mt
    );
    println!(
        "N5_TESLA_PACK|ndjson_400k|block_build_ms={:6.2}|block_q={:6.2}|block_read_pct={:5.2}|clust_build_ms={:6.2}|clust_q={:6.2}|clust_read_pct={:5.2}",
        block_build_ms, g_nd_block_q, block_read_pct, clust_build_ms, g_nd_clust_q, clust_read_pct
    );
    println!(
        "N5_VENTURI_T2|ndjson_400k|ingest_ms={:6.2}|ingest_gbps={:6.2}|t2_sel={:6.2}|t2_agg={:6.2}",
        ingest_ms, ingest_gbps, g_nd_t2_sel, g_nd_t2_agg
    );
    println!(
        "N5_TESLA_VENTURI|ndjson_400k|hyb_cnt={}|hyb_sum={}|hyb_tok_1t_u8={:6.2}|hyb_tok_mt_u8={:6.2}|hyb_tesla_1t={:6.2}|hyb_tesla_mt={:6.2}|hyb_tv_store={:6.2}|hyb_tv_read_pct={:5.2}|hyb_tv_lazy_first_ms={:6.2}|hyb_tv_lazy={:6.2}",
        hyb_cnt,
        hyb_sum,
        g_hyb_tok_1t_u8,
        g_hyb_tok_mt_u8,
        g_hyb_tesla_1t,
        g_hyb_tesla_mt,
        g_hyb_tv_store,
        hyb_tv_read_pct,
        hyb_tv_lazy_first_ms,
        g_hyb_tv_lazy
    );
    println!(
        "N5_ADAPTIVE|ndjson_400k|dense_1t={:6.2}|dense_mt={:6.2}|sparse_1t={:6.2}|sparse_mt={:6.2}|hyb_1t={:6.2}|hyb_mt={:6.2}",
        g_adap_dense_1t,
        g_adap_dense_mt,
        g_adap_sparse_1t,
        g_adap_sparse_mt,
        g_adap_hyb_1t,
        g_adap_hyb_mt
    );
}
