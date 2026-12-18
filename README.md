<p align="center">
  <img src="assets/icon.png" width="128" alt="tanukijson" />
</p>

<h1 align="center"><a href="https://youtu.be/2DVE9H8IwR4">tanukijson</a></h1>

<p align="center">
  <code>std</code> · zero dependencies · runtime-dispatched multi-core SIMD JSON engine
</p>

<p align="center">
  <a href="https://github.com/danalec/tanukijson/actions/workflows/ci.yml"><img src="https://github.com/danalec/tanukijson/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="https://crates.io/crates/tanukijson"><img src="https://img.shields.io/crates/v/tanukijson.svg" alt="crates.io" /></a>
  <a href="https://docs.rs/tanukijson"><img src="https://docs.rs/tanukijson/badge.svg" alt="docs.rs" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue.svg" alt="Apache-2.0" /></a>
</p>

Fast, self-contained JSON engine written in zero-dependency `std` Rust. At runtime it automatically dispatches the fastest SIMD kernels available on your hardware (AVX-512, AVX2, SSE4.2, NEON, WASM `simd128`, or portable SWAR) and scales across cores with a built-in `WorkerPool`.

## Highlights

- **Tape & DOM Parsing:** Pick between a zero-copy 8B/word borrowed `Tape`, a reusable SOA `FlatArena`, or a classic interned `Arena` (via both `&str` and UTF-8-validated `&[u8]` entry points like `parse_tape_bytes_into` and `parse_flat_bytes_into`).
- **Lazy On-Demand Navigation:** Skip untouched objects and arrays cleanly at bitmask/token speed with `TokenOndemand`, `LazyOndemand`, `Ondemand`, and `KeyChoker`.
- **Standard Queries:** Navigate any representation with RFC 6901 JSON Pointer and RFC 9535 JSONPath.
- **Fast Output:** Serialize borrowed strings without re-scanning (`to_string`, `TapeValue::to_json_string`) and strip whitespace with `minify`.
- **Tesla Valve NDJSON Prefiltering:** Filter selective NDJSON streams and indexed `.tvj` packs before parsing with zero false negatives (`tesla`).
- **Venturi Vertical / Columnar Engine:** Project RFC 6901 paths + array indices via Stage-1 Subtree Vaulting (with inline key prediction and hoisted 1-column specialization) into L1/L2 `ColumnBatch` SoA batches (`venturi`) and v2 `.tvs`/`.tvc` stripes (`DiskFile` + `BoundedFilePool`, `Mmap`, saturated-early-exit 512-bit Bloom / `JsonSig512` `ZoneMap`s, `FOR`/`DELTA`/`RLE`/stack-hashed `INT_DICT`, `SparseU64Reader`, cross-signedness fused 1-bit sparse filter evaluation, direct code-indexed `GROUP BY`, `Arc`-backed `ColCache`, append-only hot tail, and Lazy Cracking).
- **Tesla-Venturi Hybrid Queries:** Prune structured columns in `VenturiStore` (`where_dict_eq`, typed `ZoneMap`s), run `ZoneMap`-pruned `top_k_{u64,i64,f64}` queries via SoA 4-ary `Heap4`, and filter raw text predicates with Tesla `JsonSig512`/`JsonMask` (`where_raw_contains`, zero-copy lowered onto `DictStr`), with optional on-demand cracking via `VenturiStore::open_lazy`.
- **Optional Zero-DOM Graph Engine (`graph` / `graph-simd`):** Project NDJSON edge lists, shredded `VenturiStore` columns, or GeoJSON `LineString`s directly into `CsrGraph` without building a DOM, run sub-millisecond `shortest_path`, `driving_distance`, `k_nearest`, weighted `voronoi`, and parallel `od_cost_matrix_par` via `bpath` / runtime-auto-detecting `bpath-simd`, or auto-cluster `.tvj` packs via `PackBuilder::add_ndjson_auto_clustered`.

## Performance Highlights (`v0.5.2`, AMD Ryzen 9 7950X3D, Zen 4 Raphael AVX-512 vs `simdjson` AVX-512)

> Measured natively on Windows 11 Pro N (`AMD Ryzen 9 7950X3D`, Zen 4 Raphael, 16C/32T, AVX-512). Both use single-TU unity / `LTO=thin` `-march=native` (`-C target-cpu=native`) builds, equal thread counts (`threads=32`), pre-warmed persistent pools, and identical checksums ([benchmarks.md](docs/benchmarks.md)).

### Single-Document Parser vs Parser (`&[u8]` UTF-8 validated vs `&str` pre-validated)

| Workload | `tanukijson` (`&[u8]`) | `tanukijson` (`&str`) | `simdjson` (`AVX-512`) | Ratio (`&[u8]` / `&str`) |
| :--- | ---: | ---: | ---: | ---: |
| Stage 1 Structural Tokens (14-corpus geomean) | `15.69 GB/s` | **`18.67 GB/s`** | `17.78 GB/s` | `0.88x` / **`1.05x`** (`s1_slim`: `20.12 GB/s`) |
| Full DOM Parse (14-corpus geomean, `Tape`) | `3.39 GB/s` | **`3.63 GB/s`** | `3.43` padded / `2.90` unpad | `0.99x` / **`1.06x`** pad (`1.17x` / `1.25x` unpad) |
| SIMD Minify (14-corpus geomean) | `20.42 GB/s` | **`38.62 GB/s`** | `36.80 GB/s` | `0.55x` / **`1.05x`** |
| Compact Serialize DOM (14-corpus geomean, `Tape`) | `(from Tape)` | **`3.65 GB/s`** | `2.08 GB/s` | **`1.75x`** (wins **`14/14`**) |
| `distinct_user_id` (`twitter.json`, 115 IDs) | `5.73 GB/s` (`tok`) | **`11.17 GB/s`** (`tok`) | `10.41 GB/s` (`od`) | `0.55x` / **`1.07x`** |
| `top_tweet` (`twitter.json`) | `5.35 GB/s` (`tok`) | `10.61 GB/s` (`tok`) | **`10.72 GB/s`** (`od`) | `0.50x` / `0.99x` |
| `find_tweet` (`twitter.json`) | `7.01 GB/s` (`tok`) | **`17.04 GB/s`** (`tok`) | `15.51 GB/s` (`od`) | `0.45x` / **`1.10x`** |
| `partial_tweets` (`twitter.json`, 100 docs) | `5.68 GB/s` (`tok`) | **`10.69 GB/s`** (`tok`) | `10.51 GB/s` (`od`) | `0.54x` / **`1.02x`** |
| JSON Pointer (`twitter` / `citm`) | `6.92` / `15.49` (`Lazy`) | **`16.68`** / **`19.32 GB/s`** (`Lazy`) | `10.49` / `17.55` (`od`) | `0.66x`/`0.88x` (**`1.59x`**/**`1.10x`** `&str`) |
| `canada_coords` (`canada.json`, `for_each_f64_pair`) | **`2.05 GB/s`** (`pair`) | **`2.11 GB/s`** (`pair`) | `1.75 GB/s` (`od`) | **`1.17x`** / **`1.21x`** (generic: `1.65` / `1.70 GB/s` → `0.94x` / `0.97x`) |

> **Why `&[u8]` lags on `twitter.json` / `random.json`:** `tanukijson` currently validates non-ASCII UTF-8 via scalar `std::str::from_utf8`, whereas `simdjson` fuses AVX-512 UTF-8 validation directly into Stage 1. On pre-validated `&str`, `tanukijson` leads across Stage-1, DOM, Minify, Serialize, and 5 of 6 canonical query workloads (at `0.99x` parity on `top_tweet`).

### Multi-Document NDJSON Parser vs Parser (`&[u8]` UTF-8 validated, persistent `32T` pool)

| Workload | `tanukijson` `1T` / `32T` | `simdjson` `1T` / `32T` | Ratio (`32T`) |
| :--- | ---: | ---: | ---: |
| `amazon_cellphones_100x` (`27.77 MB`, `HashMap` merge) | **`5.47`** / **`49.44 GB/s`** | `4.38` / `39.55 GB/s` | **`1.25x`** (`1T`) / **`1.25x`** (`32T`; `lazy`: `44.42 GB/s`) |
| `ndjson_400k` full `SUM` (`39.15 MB`) | `4.57` / **`47.77 GB/s`** | `4.91` / `33.40 GB/s` | **`1.43x`** (`Venturi T1`: `28.06 GB/s`) |
| `ndjson_400k` selective `0.5%` (full parse) | `3.84` / **`42.75 GB/s`** | `4.31` / `31.02 GB/s` | **`1.38x`** |
| `ndjson_400k` selective agg (`0.5%` & `>5000`, full parse) | **`4.69`** / **`47.96 GB/s`** | `4.64` / `32.21 GB/s` | **`1.01x`** (`1T`) / **`1.49x`** (`32T`) |
| `ndjson_400k` hybrid `status=="ok" && msg.contains("nvme0")` | **`3.34`** / **`36.24 GB/s`** | `2.98` / `24.84 GB/s` | **`1.12x`** (`1T`) / **`1.46x`** (`32T`) |

### Optional Accelerators on `ndjson_400k` (Tesla, Venturi Tier 2, Tesla-Venturi Hybrid)

> Different workload classes from raw full-JSON parsing: **Tesla** prefilters bytes or queries `.tvj` packs; **Venturi Tier 2** queries a pre-ingested columnar store (`ingest`: **`7.85 ms`**, `4.98 GB/s`).

| Engine / Mode | Workload | Throughput / Latency | Notes |
| :--- | :--- | ---: | :--- |
| Tesla Streaming (`JsonMask` + `LazyOndemand`) | Selective `0.5%` / Agg / Hybrid | **`16.91`** (`1T`) / **`108.01`** (`32T`) · **`108.47`** · **`134.05 GB/s`** | Zero build cost (`tesla_bench` `NibblePrefilter 1T`: **`48.24 GB/s`**) |
| Tesla `.tvj` PackStore (`Clustered-64K`) | Selective `0.5%` (`JsonSig512`) | **`194.62 GB/s`** (`0.51%` read) | One-time build: `33.22 ms` (`tesla_bench`: **`608.86 GB/s`**) |
| Venturi Tier 2 (`VenturiStore`) | Selective `0.5%` / Agg | **`2,402.07`** / **`1,872.61 GB/s`** | Pre-ingested (`ingest`: **`7.85 ms`** / `4.98 GB/s`) |
| **Tesla-Venturi Hybrid** (`DictStr` + `JsonSig512`) | `status=="ok" && msg.contains("nvme0")` | **`1,644.03 GB/s`** (`0.34%` read) | Zero-copy `RawContains -> DictStr` lowering (**18.8×** vs `v0.4.0`); `open_lazy` `21.32 ms` first / `4.36 GB/s` warm |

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
# Default (tape, ondemand, minify, dom, query, tesla, venturi)
tanukijson = "0.5.2"

# Minimal core only (tape + ondemand + minify)
tanukijson = { version = "0.5.2", default-features = false }

# Optional zero-DOM graph engine powered by bpath-simd (runtime SIMD auto-detection) or portable bpath (`graph`)
tanukijson = { version = "0.5.2", features = ["graph-simd"] }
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
```

## Documentation

- [Architecture & Modules](docs/architecture.md) — Stage 1/Stage 2 layout, feature matrix, and local check commands
- [Tesla Valve Guide](docs/tesla-valve.md) — Diodic NDJSON masks, `.tvj` pack indexing, and when to use each layer
- [Venturi Architecture Guide](docs/venturi.md) — Vertical SoA projection, shredded `.tvs` stripes, Zone Maps, and Lazy Cracking
- [Benchmarks & Comparisons](docs/benchmarks.md) — Apples-to-apples `simdjson` comparison, `json_bench`, `tesla_bench`, `venturi_bench`, and methodology
- [Changelog](CHANGELOG.md) — Release history through `0.5.2`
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
