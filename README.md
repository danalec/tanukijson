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

## Performance Highlights (`v0.6.0`, AMD Ryzen 9 7950X3D, Zen 4 Raphael AVX-512 vs `simdjson` AVX-512)

> Measured natively on Windows 11 Pro N (`AMD Ryzen 9 7950X3D`, Zen 4 Raphael, 16C/32T, AVX-512). Both use single-TU unity / `LTO=thin` `-march=native` (`-C target-cpu=native`) builds, equal thread counts (`threads=32`), pre-warmed persistent pools, and identical checksums ([benchmarks.md](docs/benchmarks.md)).

### Single-Document Parser vs Parser (`&[u8]` UTF-8 validated vs `&str` pre-validated)

| Workload | `tanukijson` (`&[u8]`) | `tanukijson` (`&str`) | `simdjson` (`AVX-512`) | Ratio (`&[u8]` / `&str`) |
| :--- | ---: | ---: | ---: | ---: |
| Stage 1 Structural Tokens (14-corpus geomean) | **`17.28 GB/s`** | **`19.11 GB/s`** | `17.23 GB/s` | **`1.00x`** / **`1.11x`** (`s1_slim`: `19.68 GB/s`) |
| Full DOM Parse (14-corpus geomean, `Tape`) | **`3.60 GB/s`** | **`3.66 GB/s`** | `3.31` padded / `2.82` unpad | **`1.09x`** / **`1.11x`** pad (**`1.28x`** / **`1.30x`** unpad) |
| SIMD Minify (14-corpus geomean) | `34.01 GB/s` | **`38.34 GB/s`** | `36.07 GB/s` | `0.94x` / **`1.06x`** |
| Compact Serialize DOM (14-corpus geomean, `Tape`) | `(from Tape)` | **`3.54 GB/s`** | `2.08 GB/s` | **`1.70x`** (wins **`14/14`**) |
| `distinct_user_id` (`twitter.json`, 115 IDs) | **`9.40 GB/s`** (`tok`) | **`10.54 GB/s`** (`tok`) | `9.36 GB/s` (`od`) | **`1.00x`** / **`1.13x`** |
| `top_tweet` (`twitter.json`) | **`10.56 GB/s`** (`tok`) | **`11.08 GB/s`** (`tok`) | `8.02 GB/s` (`od`) | **`1.32x`** / **`1.38x`** |
| `find_tweet` (`twitter.json`) | **`14.97 GB/s`** (`tok`) | **`16.73 GB/s`** (`tok`) | `12.60 GB/s` (`od`) | **`1.19x`** / **`1.33x`** |
| `partial_tweets` (`twitter.json`, 100 docs) | **`9.45 GB/s`** (`tok`) | **`10.54 GB/s`** (`tok`) | `9.28 GB/s` (`od`) | **`1.02x`** / **`1.14x`** |
| JSON Pointer (`twitter` / `citm`) | **`14.61`** / **`18.01 GB/s`** (`Lazy`) | **`16.08`** / **`19.02 GB/s`** (`Lazy`) | `9.90` / `16.81` (`od`) | **`1.48x`**/**`1.07x`** (`&[u8]`), **`1.62x`**/**`1.13x`** (`&str`) |
| `canada_coords` (`canada.json`, `for_each_f64_pair`) | **`2.03 GB/s`** (`pair`) | **`2.02 GB/s`** (`pair`) | `1.67 GB/s` (`od`) | **`1.22x`** / **`1.21x`** (generic: `1.69` / `1.70 GB/s` → **`1.01x`** / **`1.02x`**) |

> **Fused Keiser-Lemire UTF-8 validation changes the picture:** `v0.6.0` fuses `AVX-512BW` / `AVX2` / `NEON` Keiser-Lemire UTF-8 validation directly into Stage 1, so the UTF-8-validated `&[u8]` entry points now lead `simdjson` AVX-512 across Stage 1, DOM parsing, Serialize, and all 6/6 Suite-4 query workloads (`1.004x` to `1.48x` via `TokenOndemand` / `LazyOndemand` / `for_each_f64_pair`), plus 5/5 Suite-5 `32T` multi-core NDJSON workloads. Note that `simdjson::minify()` skips UTF-8 validation entirely: `min_str` (`38.34 GB/s` = `1.06x`) is the apples-to-apples comparison, while `min_u8` (`34.01 GB/s`) performs minification *and* full RFC 3629 UTF-8 validation in a single pass (up **+66.6%** vs `v0.5.2`).

### Multi-Document NDJSON Parser vs Parser (`&[u8]` UTF-8 validated, persistent `32T` pool)

| Workload | `tanukijson` `1T` / `32T` | `simdjson` `1T` / `32T` | Ratio (`32T`) |
| :--- | ---: | ---: | ---: |
| `amazon_cellphones_100x` (`27.77 MB`, `HashMap` merge) | **`4.81`** / **`47.51 GB/s`** | `4.04` / `38.22 GB/s` | **`1.19x`** (`1T`) / **`1.24x`** (`32T`; `lazy`: `41.97 GB/s`) |
| `ndjson_400k` full `SUM` (`39.15 MB`) | `4.16` / **`41.01 GB/s`** | `4.83` / `30.10 GB/s` | **`1.36x`** (`Venturi T1`: `25.37 GB/s`) |
| `ndjson_400k` selective `0.5%` (full parse) | `3.82` / **`39.16 GB/s`** | `4.18` / `29.68 GB/s` | **`1.32x`** |
| `ndjson_400k` selective agg (`0.5%` & `>5000`, full parse) | **`4.57`** / **`45.31 GB/s`** | `4.57` / `30.88 GB/s` | **`1.00x`** (`1T`) / **`1.47x`** (`32T`) |
| `ndjson_400k` hybrid `status=="ok" && msg.contains("nvme0")` | **`3.24`** / **`31.98 GB/s`** | `2.93` / `22.54 GB/s` | **`1.11x`** (`1T`) / **`1.42x`** (`32T`) |

### Optional Accelerators on `ndjson_400k` (Tesla, Venturi Tier 2, Tesla-Venturi Hybrid)

> Different workload classes from raw full-JSON parsing: **Tesla** prefilters bytes or queries `.tvj` packs; **Venturi Tier 2** queries a pre-ingested columnar store (`ingest`: **`8.12 ms`**, `4.82 GB/s`).

| Engine / Mode | Workload | Throughput / Latency | Notes |
| :--- | :--- | ---: | :--- |
| Tesla Streaming (`JsonMask` + `LazyOndemand`) | Selective `0.5%` / Agg / Hybrid | **`18.31`** (`1T`) / **`104.33`** (`32T`), **`104.11`**, **`127.28 GB/s`** | Zero build cost (`nib_1t`: **`39.20 GB/s`**) |
| Tesla `.tvj` PackStore (`Clustered-64K`) | Selective `0.5%` (`JsonSig512`) | **`186.84 GB/s`** (`0.51%` read) | One-time build: `34.12 ms` |
| Venturi Tier 2 (`VenturiStore`) | Selective `0.5%` / Agg | **`2,357.14`** / **`1,854.41 GB/s`** | Pre-ingested (`ingest`: **`8.12 ms`** / `4.82 GB/s`) |
| **Tesla-Venturi Hybrid** (`DictStr` + `JsonSig512`) | `status=="ok" && msg.contains("nvme0")` | **`1,509.35 GB/s`** (`0.34%` read) | Zero-copy `RawContains -> DictStr` lowering; `open_lazy` `23.14 ms` first / `4.24 GB/s` warm |

### Optional Zero-DOM Graph Engine (`graph-simd` / `bpath-simd`, auto-detected `AVX-512`)

| Workload (`graph_bench`, AMD Ryzen 9 7950X3D) | Latency / Throughput | Notes |
| :--- | ---: | :--- |
| Zero-DOM NDJSON -> `CsrGraph` (`50,176` nodes, `199,808` CSR arcs) | **`4.85 ms`** (`561.46 MB/s`) | Parallel Venturi projection, zero DOM |
| `k_nearest (k=500)` / `driving_distance (budget=800, 983 nodes)` | **`0.009 ms`** / **`0.019 ms`** | Generation-stamped sparse TLS `Workspace` |
| `shortest_path` (corner-to-corner) / `voronoi` (`64` seeds, full 50k graph) | **`1.507 ms`** / **`1.968 ms`** | Auto-selected exact integer `dial2` executor |
| `od_cost_matrix_par` (`64×64 = 4,096` pairs, `budget=4000`) | **`12.41 ms`** | Lock-free multi-core `WorkerPool` fan-out |
| GeoJSON `FeatureCollection` (`10k` nodes, `39.6k` arcs, `HaversineMetersInt`) | **`5.94 ms`** ingest / **`0.281 ms`** route | `TokenOndemand::for_each_f64_pair`, 199-hop path |
| `PackBuilder::add_ndjson_auto_clustered` (`40k` docs, zero `route_key`) | **`0.023 ms`** query (**`6.3×`** vs unclustered `0.144 ms`) | Build `16.23 ms`; prunes **`71/82`** blocks (`-81.5%` I/O) via `bpath::voronoi` |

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

See [Benchmarks & Comparisons](docs/benchmarks.md) for the full corpus breakdown, `json_bench`, `tesla_bench`, `venturi_bench`, `graph_bench`, and CachyOS numbers.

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
