// SPDX-License-Identifier: Apache-2.0

//! End-to-end throughput benchmark for `tanukijson::codec` + `derive_json!` (zero external crates):
//! 1. Single-document zero-copy `Order<'a>` struct decode (`from_slice`) & encode (`to_vec_into`)
//! 2. 200k-row (~24 MiB) typed NDJSON streaming (`for_each_ndjson`), `1T` & multi-core `MT` decode/encode
//! 3. 100k-coordinate GeoJSON `[f64; 2]` ring decode (`for_each_f64_pair`) & 2-way pipelined encode
//! 4. 200k-element `Vec<u64>` + `Vec<f64>` numeric batch decode & encode

use std::borrow::Cow;
use std::hint::black_box;
use std::time::Instant;
use tanukijson::codec::{
    decode_ndjson, decode_ndjson_par, encode_ndjson_into, encode_ndjson_par, for_each_ndjson,
    from_slice, to_vec_into,
};
use tanukijson::{derive_json, effective_threads};

derive_json! {
    #[derive(Debug, Clone, PartialEq)]
    pub struct Order<'a> {
        pub id: u64,
        pub symbol: &'a str,
        pub venue: &'a str,
        pub note: Cow<'a, str>,
        pub qty: i32,
        pub price: f64,
        pub active: bool,
        pub tag: Option<&'a str>,
    }

    #[derive(Debug, Clone, PartialEq)]
    pub struct GeoRing {
        pub feature_id: u64,
        pub coordinates: Vec<[f64; 2]>,
    }

    #[derive(Debug, Clone, PartialEq)]
    pub struct NumericPayload {
        pub timestamps: Vec<u64>,
        pub values: Vec<f64>,
    }
}

fn best_secs(rounds: usize, mut f: impl FnMut()) -> f64 {
    f(); // warmup
    let mut best = f64::MAX;
    for _ in 0..rounds {
        let t0 = Instant::now();
        f();
        let dt = t0.elapsed().as_secs_f64();
        if dt < best {
            best = dt;
        }
    }
    best
}

fn main() {
    println!(
        "=== tanukijson::codec zero-dep typed benchmark (threads: {}) ===",
        effective_threads()
    );

    // 1. Single-record zero-copy struct microbenchmark
    let sample = Order {
        id: 9_876_543_210,
        symbol: "TANUKI",
        venue: "SA-EAST-1",
        note: Cow::Borrowed("speculative-1-inst-key-match-zero-copy"),
        qty: -1250,
        price: 1842.75,
        active: true,
        tag: Some("avx512-bmi2"),
    };
    let mut single_bytes = Vec::new();
    to_vec_into(&sample, &mut single_bytes).unwrap();
    let single_len = single_bytes.len();

    let iters_single = 200_000usize;
    let dt_dec_single = best_secs(7, || {
        let mut acc = 0u64;
        for _ in 0..iters_single {
            let o: Order<'_> = from_slice(black_box(&single_bytes)).unwrap();
            acc = acc.wrapping_add(o.id).wrapping_add(o.symbol.len() as u64);
        }
        black_box(acc);
    });
    let mut reuse_out = Vec::with_capacity(256);
    let dt_enc_single = best_secs(7, || {
        let mut acc = 0usize;
        for _ in 0..iters_single {
            reuse_out.clear();
            to_vec_into(black_box(&sample), &mut reuse_out).unwrap();
            acc = acc.wrapping_add(reuse_out.len());
        }
        black_box(acc);
    });
    let total_single_bytes = (single_len * iters_single) as f64;
    println!(
        "\n[1] Single Struct (`Order<'a>`, {} B/doc, {} iters):",
        single_len, iters_single
    );
    println!(
        "    from_slice (zero-copy): {:6.1} ns/doc  ({:6.2} GB/s)",
        dt_dec_single * 1e9 / iters_single as f64,
        total_single_bytes / dt_dec_single / 1e9
    );
    println!(
        "    to_vec_into (compact) : {:6.1} ns/doc  ({:6.2} GB/s)",
        dt_enc_single * 1e9 / iters_single as f64,
        total_single_bytes / dt_enc_single / 1e9
    );

    // 2. 200,000-record NDJSON batch (~28 MiB)
    let n_rows = 200_000usize;
    let mut rows = Vec::with_capacity(n_rows);
    for i in 0..n_rows {
        rows.push(Order {
            id: 1_000_000 + i as u64,
            symbol: if i & 1 == 0 { "TANUKI" } else { "BPATH" },
            venue: if i & 2 == 0 { "B3-SP" } else { "TYO-JP" },
            note: Cow::Borrowed("zero-third-party-crates-ndjson-pipeline"),
            qty: ((i % 2000) as i32) - 1000,
            price: (i % 10_000) as f64 * 0.125 + 10.5,
            active: (i & 3) != 0,
            tag: if i & 1 == 0 { Some("fast") } else { None },
        });
    }
    let mut ndjson_buf = Vec::new();
    encode_ndjson_into(&rows, &mut ndjson_buf).unwrap();
    let nd_bytes = ndjson_buf.len() as f64;
    println!(
        "\n[2] Typed NDJSON (`Order<'a>`, {} rows, {:.2} MiB):",
        n_rows,
        nd_bytes / (1024.0 * 1024.0)
    );

    let dt_nd_stream = best_secs(7, || {
        let mut sum = 0u64;
        for_each_ndjson::<Order<'_>, _>(black_box(&ndjson_buf), |o| {
            sum = sum.wrapping_add(o.id);
            Ok(true)
        })
        .unwrap();
        black_box(sum);
    });
    println!(
        "    for_each_ndjson (1T stream): {:6.2} ms  ({:6.2} GB/s, {:6.1} M rows/s)",
        dt_nd_stream * 1e3,
        nd_bytes / dt_nd_stream / 1e9,
        n_rows as f64 / dt_nd_stream / 1e6
    );

    let dt_nd_dec_1t = best_secs(7, || {
        let v: Vec<Order<'_>> = decode_ndjson(black_box(&ndjson_buf)).unwrap();
        assert_eq!(v.len(), n_rows);
        black_box(v.len());
    });
    println!(
        "    decode_ndjson   (1T Vec)   : {:6.2} ms  ({:6.2} GB/s, {:6.1} M rows/s)",
        dt_nd_dec_1t * 1e3,
        nd_bytes / dt_nd_dec_1t / 1e9,
        n_rows as f64 / dt_nd_dec_1t / 1e6
    );

    let dt_nd_dec_mt = best_secs(9, || {
        let v: Vec<Order<'_>> = decode_ndjson_par(black_box(&ndjson_buf)).unwrap();
        assert_eq!(v.len(), n_rows);
        black_box(v.len());
    });
    println!(
        "    decode_ndjson_par (MT Vec) : {:6.2} ms  ({:6.2} GB/s, {:6.1} M rows/s)",
        dt_nd_dec_mt * 1e3,
        nd_bytes / dt_nd_dec_mt / 1e9,
        n_rows as f64 / dt_nd_dec_mt / 1e6
    );

    let mut enc_1t_buf = Vec::with_capacity(ndjson_buf.len() + 4096);
    let dt_nd_enc_1t = best_secs(7, || {
        enc_1t_buf.clear();
        encode_ndjson_into(black_box(&rows), &mut enc_1t_buf).unwrap();
        assert_eq!(enc_1t_buf.len(), ndjson_buf.len());
        black_box(enc_1t_buf.len());
    });
    println!(
        "    encode_ndjson_into (1T)    : {:6.2} ms  ({:6.2} GB/s, {:6.1} M rows/s)",
        dt_nd_enc_1t * 1e3,
        nd_bytes / dt_nd_enc_1t / 1e9,
        n_rows as f64 / dt_nd_enc_1t / 1e6
    );

    let dt_nd_enc_mt = best_secs(9, || {
        let out = encode_ndjson_par(black_box(&rows)).unwrap();
        assert_eq!(out.len(), ndjson_buf.len());
        black_box(out.len());
    });
    println!(
        "    encode_ndjson_par  (MT)    : {:6.2} ms  ({:6.2} GB/s, {:6.1} M rows/s)",
        dt_nd_enc_mt * 1e3,
        nd_bytes / dt_nd_enc_mt / 1e9,
        n_rows as f64 / dt_nd_enc_mt / 1e6
    );

    // 3. GeoJSON coordinate ring (`Vec<[f64; 2]>`)
    let n_coords = 100_000usize;
    let ring = GeoRing {
        feature_id: 42,
        coordinates: (0..n_coords)
            .map(|i| {
                [
                    -46.6333 + (i as f64) * 0.000125,
                    -23.5505 + (i as f64) * 0.000075,
                ]
            })
            .collect(),
    };
    let mut geo_buf = Vec::new();
    to_vec_into(&ring, &mut geo_buf).unwrap();
    let geo_bytes = geo_buf.len() as f64;
    println!(
        "\n[3] GeoJSON Coordinate Ring (`Vec<[f64; 2]>`, {} pairs, {:.2} MiB):",
        n_coords,
        geo_bytes / (1024.0 * 1024.0)
    );

    let dt_geo_dec = best_secs(9, || {
        let parsed: GeoRing = from_slice(black_box(&geo_buf)).unwrap();
        assert_eq!(parsed.coordinates.len(), n_coords);
        black_box(parsed.coordinates[0][0]);
    });
    let mut geo_out = Vec::with_capacity(geo_buf.len() + 1024);
    let dt_geo_enc = best_secs(9, || {
        geo_out.clear();
        to_vec_into(black_box(&ring), &mut geo_out).unwrap();
        assert_eq!(geo_out.len(), geo_buf.len());
        black_box(geo_out.len());
    });
    println!(
        "    from_slice (`for_each_f64_pair`)  : {:6.2} ms  ({:6.2} GB/s)",
        dt_geo_dec * 1e3,
        geo_bytes / dt_geo_dec / 1e9
    );
    println!(
        "    to_vec_into (`write_f64_pair_ptr`): {:6.2} ms  ({:6.2} GB/s)",
        dt_geo_enc * 1e3,
        geo_bytes / dt_geo_enc / 1e9
    );

    // 4. Batched `Vec<u64>` + `Vec<f64>` numeric payload
    let n_nums = 150_000usize;
    let payload = NumericPayload {
        timestamps: (0..n_nums)
            .map(|i| 1_700_000_000_000u64 + (i as u64) * 250)
            .collect(),
        values: (0..n_nums).map(|i| (i as f64) * 0.375 - 5000.25).collect(),
    };
    let mut num_buf = Vec::new();
    to_vec_into(&payload, &mut num_buf).unwrap();
    let num_bytes = num_buf.len() as f64;
    println!(
        "\n[4] Numeric Arrays (`Vec<u64>` + `Vec<f64>`, {}x2 elems, {:.2} MiB):",
        n_nums,
        num_bytes / (1024.0 * 1024.0)
    );

    let dt_num_dec = best_secs(9, || {
        let parsed: NumericPayload = from_slice(black_box(&num_buf)).unwrap();
        assert_eq!(parsed.values.len(), n_nums);
        black_box(parsed.timestamps[0]);
    });
    let mut num_out = Vec::with_capacity(num_buf.len() + 1024);
    let dt_num_enc = best_secs(9, || {
        num_out.clear();
        to_vec_into(black_box(&payload), &mut num_out).unwrap();
        assert_eq!(num_out.len(), num_buf.len());
        black_box(num_out.len());
    });
    println!(
        "    from_slice  : {:6.2} ms  ({:6.2} GB/s)",
        dt_num_dec * 1e3,
        num_bytes / dt_num_dec / 1e9
    );
    println!(
        "    to_vec_into : {:6.2} ms  ({:6.2} GB/s)",
        dt_num_enc * 1e3,
        num_bytes / dt_num_enc / 1e9
    );
}
