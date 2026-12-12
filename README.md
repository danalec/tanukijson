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
- **Venturi Vertical / Columnar Engine:** Project RFC 6901 paths + array indices via Stage-1 Subtree Vaulting into L1/L2 `ColumnBatch` SoA batches (`venturi`) and v2 `.tvs`/`.tvc` stripes (`DiskFile` + `BoundedFilePool`, `Mmap`, 512-bit Bloom / `JsonSig512` `ZoneMap`s, `FOR`/`DELTA`/`RLE`/`INT_DICT`, `SparseU64Reader`, fused 1-bit sparse filter evaluation, `GROUP BY`, append-only hot tail, and Lazy Cracking).

## Performance Highlights (Ryzen 9 7950X3D, AVX-512 vs `simdjson icelake`)

| Workload | `tanukijson` | `simdjson` (`icelake`) | Speedup |
| :--- | ---: | ---: | ---: |
| Stage 1 Structural Scan (14-corpus geomean) | **`19.58 GB/s`** (`s1_tok`) | `18.11 GB/s` | **`1.08x`** (`12/14` corpora) |
| Full DOM Parse (14-corpus geomean) | **`3.63 GB/s`** (`Tape`) | `3.58` / `2.97 GB/s` | **`1.01x`** padded / **`1.22x`** unpadded |
| SIMD Minify (14-corpus geomean) | **`39.53 GB/s`** | `37.76 GB/s` | **`1.05x`** (peaks **`49.27 GB/s`**) |
| Compact Serialize DOM (14-corpus geomean) | **`3.72 GB/s`** (`Tape`) | `2.23 GB/s` | **`1.67x`** (`14/14` corpora) |
| `find_tweet` (`twitter.json`) | **`17.42 GB/s`** (`TokenOndemand`) | `16.15 GB/s` (`od`) | **`1.08x`** vs `od` |
| JSON Pointer (`twitter` / `citm`) | **`15.48`** / **`18.48 GB/s`** | `10.76` / `17.96 GB/s` | **`1.44x`** / **`1.03x`** |
| `ndjson_400k` full `SUM` (`39.15 MB`) | **`33.98 GB/s`** (`Venturi T1 MT`) | `6.75 GB/s` (`od_thr`) | **`5.03x`** MT (`1.00x` `1T` `tok`) |
| `ndjson_400k` selective `0.5%` | **`114.18–119.30 GB/s`** (`Tesla MT`) / **`2,563.38 GB/s`** (`Venturi T2`) | `15.78 GB/s` (`MT`) | **`7.24x`** (`Tesla`) / **`162x`** (`Tier 2`) |

See [Benchmarks & Comparisons](docs/benchmarks.md) for the full corpus breakdown, `json_bench`, `tesla_bench`, `venturi_bench`, and CachyOS numbers.

## Install

Zero runtime dependencies enabled by default:

```toml
# Default (tape, ondemand, minify, dom, query, tesla, venturi)
tanukijson = "0.3.1"

# Minimal core only (tape + ondemand + minify)
tanukijson = { version = "0.3.1", default-features = false }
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
