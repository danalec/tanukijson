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

- **Tape & DOM Parsing:** Pick between a zero-copy 8B/word borrowed `Tape`, a reusable SOA `FlatArena`, or a classic interned `Arena`.
- **Lazy On-Demand Navigation:** Skip untouched objects and arrays cleanly at bitmask/token speed with `TokenOndemand`, `LazyOndemand`, `Ondemand`, and `KeyChoker`.
- **Standard Queries:** Navigate any representation with RFC 6901 JSON Pointer and RFC 9535 JSONPath.
- **Fast Output:** Serialize borrowed strings without re-scanning (`to_string`, `TapeValue::to_json_string`) and strip whitespace with `minify`.
- **Tesla Valve NDJSON Prefiltering:** Filter selective NDJSON streams and indexed `.tvj` packs before parsing with zero false negatives (`tesla`).
- **Venturi Vertical / Columnar Engine:** Project RFC 6901 paths + array indices via Stage-1 Subtree Vaulting (with inline key prediction and hoisted 1-column specialization) into L1/L2 `ColumnBatch` SoA batches (`venturi`) and v2 `.tvs`/`.tvc` stripes (`DiskFile` + `BoundedFilePool`, `Mmap`, saturated-early-exit 512-bit Bloom / `JsonSig512` `ZoneMap`s, `FOR`/`DELTA`/`RLE`/stack-hashed `INT_DICT`, `SparseU64Reader`, cross-signedness fused 1-bit sparse filter evaluation, direct code-indexed `GROUP BY`, `Arc`-backed `ColCache`, append-only hot tail, and Lazy Cracking).

## Performance Highlights (Ryzen 9 7950X3D, AVX-512 vs `simdjson icelake`)

| Workload | `tanukijson` | `simdjson` (`icelake`) | Speedup |
| :--- | ---: | ---: | ---: |
| Stage 1 Structural Scan (14-corpus geomean) | **`20.29 GB/s`** (`s1_slim`) | `18.40 GB/s` | **`1.10x`** (`11/14` corpora) |
| Full DOM Parse (14-corpus geomean) | **`3.57 GB/s`** (`Tape`) | `3.54` / `2.93 GB/s` | **`1.01x`** padded / **`1.22x`** unpadded |
| SIMD Minify (14-corpus geomean) | **`40.08 GB/s`** | `38.54 GB/s` | **`1.04x`** (peaks **`52.36 GB/s`**) |
| Compact Serialize DOM (14-corpus geomean) | **`3.76 GB/s`** (`Tape`) | `2.21 GB/s` | **`1.70x`** (`14/14` corpora) |
| `top_tweet` / `find_tweet` (`twitter.json`) | **`11.05`** (`tok`) / **`16.32 GB/s`** (`Lazy`) | `10.65` / `15.95 GB/s` (`od`) | **`1.04x`** / **`1.02x`** vs `od` |
| JSON Pointer (`twitter` / `citm`) | **`16.05`** / **`19.36 GB/s`** (`Lazy`) | `10.94` / `18.65 GB/s` | **`1.47x`** / **`1.04x`** |
| `canada_coords` (`canada.json`) | **`2.10 GB/s`** (`TokenOndemand`) | `1.83 GB/s` (`od`) | **`1.15x`** vs `od` |
| `ndjson_400k` full `SUM` (`39.15 MB`) | **`32.23 GB/s`** (`Venturi T1 MT`) | `5.45 GB/s` (`od_thr`) | **`5.91x`** MT |
| `ndjson_400k` selective `0.5%` | **`101.84 GB/s`** (`Tesla MT`) / **`2,476.15`** (`sel`) / **`1,916.35 GB/s`** (`agg`) (`Venturi T2`) | `15.24 GB/s` (`MT`) | **`6.68x`** (`Tesla`) / **`162x`** (`Tier 2`) |

See [Benchmarks & Comparisons](docs/benchmarks.md) for the full corpus breakdown, `json_bench`, `tesla_bench`, `venturi_bench`, and CachyOS numbers.

## Install

Zero runtime dependencies enabled by default:

```toml
# Default (tape, ondemand, minify, dom, query, tesla, venturi)
tanukijson = "0.4.0"

# Minimal core only (tape + ondemand + minify)
tanukijson = { version = "0.4.0", default-features = false }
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
- [Tesla Valve Guide](docs/tesla-valve.md) — Diodic NDJSON masks, `.tnkp` pack indexing, and when to use each layer
- [Venturi Architecture Guide](docs/venturi.md) — Vertical SoA projection, shredded `.tvs` stripes, Zone Maps, and Lazy Cracking
- [Benchmarks & Comparisons](docs/benchmarks.md) — `json_bench`, `tesla_bench`, `venturi_bench`, and crossover metrics
- [Changelog](CHANGELOG.md) — Release history and upcoming `0.4.0` changes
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
