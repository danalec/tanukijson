<p align="center">
  <img src="assets/icon.png" width="128" alt="tanukijson" />
</p>

<h1 align="center"><a href="https://youtu.be/2DVE9H8IwR4">tanukijson</a></h1>

<p align="center">
  Zero-dependency <code>std</code> and <code>#![no_std] + alloc</code> Rust — runtime-dispatched multi-core SIMD JSON engine
</p>

<p align="center">
  <a href="https://github.com/danalec/tanukijson/actions/workflows/ci.yml"><img src="https://github.com/danalec/tanukijson/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="https://crates.io/crates/tanukijson"><img src="https://img.shields.io/crates/v/tanukijson.svg" alt="crates.io" /></a>
  <a href="https://docs.rs/tanukijson"><img src="https://docs.rs/tanukijson/badge.svg" alt="docs.rs" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue.svg" alt="Apache-2.0" /></a>
</p>

Fast, self-contained JSON engine written in zero-dependency Rust. It builds as a full `std` crate (multi-core `WorkerPool`, streaming I/O, mmap, Tesla and Venturi engines) or as a `#![no_std] + alloc` core for bare-metal and WASM targets, with zero external dependencies by default in both configurations. At runtime it automatically dispatches the fastest SIMD kernels available on your hardware (AVX-512, AVX2, SSE4.2, NEON, WASM `simd128`, or portable SWAR) and scales across cores with a built-in `WorkerPool`.

## Highlights

- **Fused Keiser-Lemire SIMD UTF-8 Validation:** Runtime-dispatched `AVX-512BW` / `AVX2` / `NEON` / 64-bit SWAR Keiser-Lemire state machines fused directly into Stage 1 (`json_scan`), so `&[u8]` entry points validate UTF-8 in the same pass as structural tokenization (`minify_bytes_checked`, `parse_tape_bytes_into`, `TokenOndemand::from_bytes`, `LazyOndemand::from_bytes`, and the standalone `validate_utf8`).
- **`#![no_std] + alloc` Core:** `default-features = false` builds a bare-metal `no_std + alloc` crate (`x86_64-unknown-none`, `aarch64-unknown-none`, `wasm32-unknown-unknown`) with optional `dom`, `query`, and `serde` layers on top, still with zero external dependencies.
- **Tape & DOM Parsing:** Pick between a zero-copy 8B/word borrowed `Tape`, a reusable SOA `FlatArena`, or a classic interned `Arena` (via both `&str` and UTF-8-validated `&[u8]` entry points like `parse_tape_bytes_into` and `parse_flat_bytes_into`).
- **Lazy On-Demand Navigation:** Skip untouched objects and arrays cleanly at bitmask/token speed with `TokenOndemand`, `LazyOndemand`, `Ondemand`, and `KeyChoker`.
- **Standard Queries:** Navigate any representation with RFC 6901 JSON Pointer and RFC 9535 JSONPath, including zero-DOM streaming JSONPath evaluated directly over Stage-1 `TokenOndemand` (`CompiledJsonPath::query_ondemand_raw`, `query_ondemand_bytes_raw`, `for_each_ondemand`) with the full selector set (negative indices and slices, unions, recursive descent) and no `Tape` or `Arena` built.
- **Fast Output:** Serialize borrowed strings without re-scanning (`to_string`, `TapeValue::to_json_string`), strip whitespace with `minify`, and emit zero-DOM streaming output through `JsonWriter` (compact and pretty, with NDJSON `finish_line()`) or `JsonIoWriter` (a 64 KiB auto-flushing `std::io::Write` sink).
- **Opt-in SIMD JSONC & RFC 7396 JSON Merge Patch (`jsonc`):** Offset-preserving BOM, comment, and trailing-comma stripping (`strip_jsonc`, `strip_jsonc_in_place`, `parse_tape_jsonc_in_place`, `parse_jsonc`), surgical comment-preserving edits (`set_jsonc_field`, `remove_jsonc_field`), and RFC 7396 JSON Merge Patch (`merge_patch_json`, `merge_patch_jsonc_preserving`, `merge_patch_arena`).
- **Optional Zero-Copy `serde` Bridge (`features = ["serde"]`):** `tanukijson::serde::{from_str, from_slice, from_jsonc_str, to_string, to_string_pretty, to_vec, to_writer}` streams directly over `TokenOndemand` and `JsonWriter`, borrowing `&'de str` zero-copy; default features remain 100% zero external dependencies.
- **Tesla Valve NDJSON Prefiltering:** Filter selective NDJSON streams and indexed `.tvj` packs before parsing with zero false negatives (`tesla`).
- **Venturi Vertical / Columnar Engine:** Project RFC 6901 paths + array indices via Stage-1 Subtree Vaulting (with inline key prediction and hoisted 1-column specialization) into L1/L2 `ColumnBatch` SoA batches (`venturi`) and v2 `.tvs`/`.tvc` stripes (`DiskFile` + `BoundedFilePool`, `Mmap`, saturated-early-exit 512-bit Bloom / `JsonSig512` `ZoneMap`s, `FOR`/`DELTA`/`RLE`/stack-hashed `INT_DICT`, `SparseU64Reader`, cross-signedness fused 1-bit sparse filter evaluation, direct code-indexed `GROUP BY`, `Arc`-backed `ColCache`, append-only hot tail, and Lazy Cracking).
- **Tesla-Venturi Hybrid Queries:** Prune structured columns in `VenturiStore` (`where_dict_eq`, typed `ZoneMap`s), run `ZoneMap`-pruned `top_k_{u64,i64,f64}` queries via SoA 4-ary `Heap4`, and filter raw text predicates with Tesla `JsonSig512`/`JsonMask` (`where_raw_contains`, zero-copy lowered onto `DictStr`), with optional on-demand cracking via `VenturiStore::open_lazy`.
- **Optional Zero-DOM Graph Engine (`graph` / `graph-simd`):** Project NDJSON edge lists, shredded `VenturiStore` columns, or GeoJSON `LineString`s directly into `CsrGraph` without building a DOM, run sub-millisecond `shortest_path`, `driving_distance`, `k_nearest`, weighted `voronoi`, and parallel `od_cost_matrix_par` via `bpath` / runtime-auto-detecting `bpath-simd`, or auto-cluster `.tvj` packs via `PackBuilder::add_ndjson_auto_clustered`.

## Performance Highlights (`v0.6.0`, CachyOS, AMD Ryzen 7 255, AVX-512 vs `simdjson` AVX-512)

> Measured natively on `CachyOS` (`Linux 7.3.8-1-cachyos x86_64`, `AMD Ryzen 7 255 w/ Radeon 780M Graphics`, 5 cores / 10 threads, runtime-dispatched AVX-512, `tmpfs`, `HEAD 0978288`, `2026-12-18T13:24:36Z`). Both use single-TU unity / `LTO=thin` `-march=native` (`-C target-cpu=native`) builds, equal thread counts (`threads=10`), pre-warmed persistent pools, and identical checksums ([benchmarks.md](docs/benchmarks.md)).

### Single-Document Parser vs Parser (`&[u8]` UTF-8 validated vs `&str` pre-validated)

| Workload | `tanukijson` (`&[u8]`) | `tanukijson` (`&str`) | `simdjson` (`AVX-512`) | Ratio (`&[u8]` / `&str`) |
| :--- | ---: | ---: | ---: | ---: |
| Stage 1 Structural Tokens (14-corpus geomean) | **`14.27 GB/s`** | **`15.46 GB/s`** | `13.25 GB/s` | **`1.08x`** / **`1.17x`** (`s1_slim`: `14.83 GB/s`) |
| Full DOM Parse (14-corpus geomean, `Tape`) | **`2.97 GB/s`** | **`3.05 GB/s`** | `2.66` padded / `2.23` unpad | **`1.12x`** / **`1.15x`** pad (**`1.33x`** / **`1.37x`** unpad) |
| SIMD Minify (14-corpus geomean) | `26.09 GB/s` | **`29.07 GB/s`** | `26.46 GB/s` | `0.99x` / **`1.10x`** |
| Compact Serialize DOM (14-corpus geomean, `Tape`) | `(from Tape)` | **`3.28 GB/s`** | `1.74 GB/s` | **`1.89x`** (wins **`13/14`**) |
| `distinct_user_id` (`twitter.json`, 115 IDs) | `6.84 GB/s` (`tok`) | **`7.12 GB/s`** (`tok`) | `6.90 GB/s` (`od`) | `0.99x` / **`1.03x`** |
| `top_tweet` (`twitter.json`) | `4.29 GB/s` (`tok`) | `4.50 GB/s` (`tok`) | `9.40 GB/s` (`od`) | `0.46x` / `0.48x` (`Lazy`: `5.57` / `5.86 GB/s` → `0.59x` / `0.62x`) |
| `find_tweet` (`twitter.json`) | `10.07 GB/s` (`tok`) | `10.88 GB/s` (`tok`) | `13.77 GB/s` (`od`) | `0.73x` / `0.79x` |
| `partial_tweets` (`twitter.json`, 100 docs) | `6.01 GB/s` (`tok`) | `8.97 GB/s` (`tok`) | `9.07 GB/s` (`od`) | `0.66x` / `0.99x` |
| JSON Pointer (`twitter` / `citm`) | **`12.75`** / `14.95 GB/s` (`Lazy`) | **`13.76`** / `15.38 GB/s` (`Lazy`) | `9.07` / `15.41` (`od`) | **`1.41x`**/`0.97x` (`&[u8]`), **`1.52x`**/`1.00x` (`&str`; `tok` `8.89`/`15.52` → `0.98x`/`1.01x`, `9.65`/`15.88` → `1.06x`/`1.03x`) |
| `canada_coords` (`canada.json`, `for_each_f64_pair`) | **`1.74 GB/s`** (`pair`) | **`1.75 GB/s`** (`pair`) | `1.52 GB/s` (`od`) | **`1.14x`** / **`1.15x`** (generic: `1.51` / `1.51 GB/s` → `0.99x` / `0.99x`) |

> **Fused Keiser-Lemire UTF-8 validation changes the picture:** `v0.6.0` fuses `AVX-512BW` / `AVX2` / `NEON` Keiser-Lemire UTF-8 validation directly into Stage 1, so the UTF-8-validated `&[u8]` entry points now lead `simdjson` AVX-512 on Stage 1 (`14.27` / `15.46` vs `13.25 GB/s`), DOM parsing (`2.97` / `3.05` vs `2.66` padded), and Serialize (`3.28` vs `1.74 GB/s`, winning `13/14` corpora). `simdjson::minify()` skips UTF-8 validation entirely: `min_str` (`29.07 GB/s` = `1.10x`) is the apples-to-apples comparison, while `min_u8` (`26.09 GB/s`) performs minification *and* full RFC 3629 UTF-8 validation in a single pass. On-demand queries split by shape: JSON Pointer `twitter` wins via `LazyOndemand` (`1.41x` `&[u8]` / `1.52x` `&str`), `citm` is level (`0.97x` / `1.00x` via `Lazy`, `1.01x` / `1.03x` via `tok`), and `canada_coords` wins `1.14x` / `1.15x` via `for_each_f64_pair`; `simdjson` remains faster on `top_tweet`, `find_tweet`, `partial_tweets`, and `distinct_user_id` (`&[u8]`). Multi-core NDJSON leads on `amazon_cellphones_100x` (`1.19x` `1T` / `1.46x` `10T`) and `ndjson_400k` selective agg (`agg_tok_mt_u8`: `17.53` vs `17.21 GB/s` = `1.02x`).

### Multi-Document NDJSON Parser vs Parser (`&[u8]` UTF-8 validated, persistent `10T` pool)

| Workload | `tanukijson` `1T` / `10T` | `simdjson` `1T` / `10T` | Ratio (`10T`) |
| :--- | ---: | ---: | ---: |
| `amazon_cellphones_100x` (`27.77 MB`, `HashMap` merge) | **`4.75`** / **`28.44 GB/s`** | `3.99` / `19.46 GB/s` | **`1.19x`** (`1T`) / **`1.46x`** (`10T`; `lazy`: `3.51` / `20.84 GB/s`) |
| `ndjson_400k` full `SUM` (`39.15 MB`) | `3.55` / `16.00 GB/s` | `4.25` / `18.16 GB/s` | `0.84x` (`1T`) / `0.88x` (`10T`; `Venturi T1`: `2.48` / `11.34 GB/s`) |
| `ndjson_400k` selective `0.5%` (full parse) | `3.25` / `14.72 GB/s` | `3.85` / `17.07 GB/s` | `0.84x` (`1T`) / `0.86x` (`10T`) |
| `ndjson_400k` selective agg (`0.5%` & `>5000`, full parse) | `3.84` / **`17.53 GB/s`** | `4.03` / `17.21 GB/s` | `0.95x` (`1T`) / **`1.02x`** (`10T`) |
| `ndjson_400k` hybrid `status=="ok" && msg.contains("nvme0")` | `2.65` / `12.22 GB/s` | `3.39` / `14.68 GB/s` | `0.78x` (`1T`) / `0.83x` (`10T`) |

### Optional Accelerators on `ndjson_400k` (Tesla, Venturi Tier 2, Tesla-Venturi Hybrid)

> Different workload classes from raw full-JSON parsing: **Tesla** prefilters bytes or queries `.tvj` packs; **Venturi Tier 2** queries a pre-ingested columnar store (`ingest`: **`11.47 ms`**, `3.41 GB/s`).

| Engine / Mode | Workload | Throughput / Latency | Notes |
| :--- | :--- | ---: | :--- |
| Tesla Streaming (`JsonMask` + `LazyOndemand`) | Selective `0.5%` / Agg / Hybrid | **`16.13`** (`1T`) / **`62.27`** (`10T`), **`71.30`**, **`68.12 GB/s`** | Zero build cost (`nib_1t`: **`37.56 GB/s`**; `sel_fast_mt` `63.68`, `agg_fast_mt` `63.05`) |
| Tesla `.tvj` PackStore (`Clustered-64K`) | Selective `0.5%` (`JsonSig512`) | **`174.72 GB/s`** (`0.51%` read) | One-time build: `60.81 ms` (`Block-64K`: build `36.01 ms`, query `15.14 GB/s`, `99.99%` read) |
| Venturi Tier 2 (`VenturiStore`) | Selective `0.5%` / Agg | **`2,421.70`** / **`1,963.33 GB/s`** | Pre-ingested (`ingest`: **`11.47 ms`** / `3.41 GB/s`) |
| **Tesla-Venturi Hybrid** (`DictStr` + `JsonSig512`) | `status=="ok" && msg.contains("nvme0")` | **`1,786.17 GB/s`** (`0.34%` read) | Zero-copy `RawContains -> DictStr` lowering; `open_lazy` `26.00 ms` first / `3.78 GB/s` warm |

### Optional Zero-DOM Graph Engine (`graph-simd` / `bpath-simd`, auto-detected `AVX-512`)

| Workload (`graph_bench`, `bpath-simd`, `kernel: avx512`) | Latency / Throughput | Notes |
| :--- | ---: | :--- |
| Zero-DOM Venturi -> `CsrGraph` (`50,176` nodes, `199,808` CSR arcs) | **`6.77 ms`** (`402.16 MB/s`) | Parallel Venturi projection, zero DOM |
| `k_nearest (k=500)` / `driving_distance (budget=800, 983 nodes)` | **`0.011 ms`** / **`0.020 ms`** | Generation-stamped sparse TLS `Workspace` |
| `shortest_path` (corner-to-corner) / `voronoi` (`64` seeds, full 50k graph) | **`1.885 ms`** / **`1.953 ms`** | Auto-selected exact integer `dial2` executor |
| `od_cost_matrix_par` (`64x64 = 4,096` pairs, `budget=4000`) | **`9.45 ms`** | Lock-free multi-core `WorkerPool` fan-out |
| GeoJSON `FeatureCollection` (`10k` nodes, `39.6k` arcs, `HaversineMetersInt`) | **`5.32 ms`** ingest / **`0.278 ms`** route | `TokenOndemand::for_each_f64_pair`, 199-hop path |
| `PackBuilder::add_ndjson_auto_clustered` (`40k` docs, zero `route_key`) | **`0.043 ms`** query (**`3.33x`** vs unclustered `0.143 ms`) | Build `23.30 ms`; prunes **`71/82`** blocks (`-81.5%` I/O) via `bpath::voronoi` |

## Reproduce Benchmarks Locally

Run the self-contained harness against upstream `simdjson` and `simdjson-data` on your own CPU (`C++20 -O3 -march=native` unity build vs `RUSTFLAGS="-C target-cpu=native"`):

```bash
# Linux / macOS
./scripts/bench-vs-simdjson.sh
```

```powershell
# Windows
.\scripts\bench-vs-simdjson-windows.ps1
```

See [Benchmarks & Comparisons](docs/benchmarks.md) for the full 14-corpus breakdown, `json_bench`, `tesla_bench`, `venturi_bench`, `graph_bench`, and methodology.

## Install

Zero runtime dependencies enabled by default:

```toml
# Default (std, tape, ondemand, minify, dom, query, tesla, venturi)
tanukijson = "0.6.0"

# Minimal no_std + alloc core (tape, ondemand, minify, writer, jsonc)
tanukijson = { version = "0.6.0", default-features = false }

# Optional zero-copy serde bridge (also no_std + alloc compatible)
tanukijson = { version = "0.6.0", default-features = false, features = ["serde"] }

# Optional zero-DOM graph engine powered by bpath-simd (runtime SIMD auto-detection) or portable bpath (`graph`)
tanukijson = { version = "0.6.0", features = ["graph-simd"] }
```

## Quick Start

```rust
use tanukijson::{minify, parse_tape, LazyOndemand};

// 1. Parse into a zero-copy tape, query via JSON Pointer, and round-trip
let input = r#"{"users":[{"id":42,"name":"ada"}]}"#;
let tape = parse_tape(input).unwrap();
assert_eq!(tape.at_pointer("/users/0/name").unwrap().as_str(), Some("ada"));
assert_eq!(tape.root().to_json_string(), input);

// 2. Pull only the fields you care about on demand
let mut od = LazyOndemand::new(input).unwrap();
let id = od.root().unwrap().at_pointer("/users/0/id").unwrap().as_u64().unwrap();
assert_eq!(id, Some(42));

// 3. Strip whitespace cleanly with SIMD minification
assert_eq!(minify(" { \"ok\" : true } ").unwrap(), r#"{"ok":true}"#);

// 4. Build JSON output without a DOM
use tanukijson::JsonWriter;
let out = JsonWriter::build(|w| {
    w.object(|w| {
        w.field_u64("id", 42);
        w.field_str("name", "ada");
    });
});
assert_eq!(out, r#"{"id":42,"name":"ada"}"#);

// 5. Strip JSONC comments, then patch a field while keeping them
use tanukijson::jsonc::{set_jsonc_field, strip_jsonc};
let jsonc = r#"{ "id": 42, // note
  "name": "ada" }"#;
let plain = strip_jsonc(jsonc).unwrap();
assert_eq!(parse_tape(&plain).unwrap().at_pointer("/name").unwrap().as_str(), Some("ada"));
assert!(set_jsonc_field(jsonc, "id", "43").unwrap().contains("// note"));
```

## Documentation

- [Architecture & Modules](docs/architecture.md) — Stage 1/Stage 2 layout, feature matrix, and local check commands
- [Tesla Valve Guide](docs/tesla-valve.md) — Diodic NDJSON masks, `.tvj` pack indexing, and when to use each layer
- [Venturi Architecture Guide](docs/venturi.md) — Vertical SoA projection, shredded `.tvs` stripes, Zone Maps, and Lazy Cracking
- [Benchmarks & Comparisons](docs/benchmarks.md) — Apples-to-apples `simdjson` comparison, `json_bench`, `tesla_bench`, `venturi_bench`, and methodology
- [Changelog](CHANGELOG.md) — Release history through `0.6.0`
- [API Reference](https://docs.rs/tanukijson) — Complete crate docs on `docs.rs`

## License

Copyright 2026 Dan Alec. Licensed under `Apache-2.0`; see [LICENSE](LICENSE), [LICENSE-APACHE](LICENSE-APACHE), [COPYING](COPYING), and [NOTICE](NOTICE).

## Star history

<a href="https://star-history.com/#danalec/tanukijson&Date">
<picture>
<source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=danalec/tanukijson&type=Date&theme=dark">
<source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=danalec/tanukijson&type=Date">
<img alt="Star History Chart" src="https://api.star-history.com/svg?repos=danalec/tanukijson&type=Date&theme=dark">
</picture>
</a>
