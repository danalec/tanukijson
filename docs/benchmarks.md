# Benchmarks & Comparative Suite

## Latest Local Release Benchmarks (`v0.5.2`, AMD Ryzen 9 7950X3D, Windows 11 Pro N, AVX-512, `std`, Zero External Dependencies by Default)

> Measured natively on Microsoft Windows 11 Pro N (`10.0.26300`), AMD Ryzen 9 7950X3D (16 cores / 32 logical), `rustc 1.100.1`, `2026-12-18T08:34:53Z`, `HEAD 9b15b6a`, `RUSTFLAGS="-C target-cpu=native"`, via `.\scripts\bench-windows.ps1`:

```powershell
$env:RUSTFLAGS = "-C target-cpu=native"
.\scripts\bench-windows.ps1
```

- **`json_scan` (`throughput_probe`):** `32KiB slim_1T 18221.3 MB/s`, `32KiB slim_MT 18280.4 MB/s`, `32KiB tok_MT 17537.5 MB/s`, `4MiB slim_1T 18377.8 MB/s`, `4MiB slim_MT 18355.1 MB/s`, `4MiB tok_MT 15130.4 MB/s`.
- **`json_bench` (1T in-repo):**
  - `gltf` (`1,120,866 B`): `scan 33.06 GB/s` (`0.03 ms`), `scan_compact 13.70 GB/s`, `scan_compact_light 15.88 GB/s` (`0.07 ms`), `scan_bitmasks 19.09 GB/s` (`0.06 ms`), `arena 0.30 GB/s`, `tape 1.57 GB/s` (`0.71 ms`), `flat_arena 0.56 GB/s`, `to_string 1.05 GB/s`, `to_string_pretty 0.74 GB/s`, `ondemand skip 0.74 GB/s`, `ondemand lazy+choker 3.95 GB/s` (`0.28 ms`), `ondemand lazy-bm+choker 5.37 GB/s` (`0.21 ms`).
  - `safetensors` (`2,435,097 B`): `scan 33.31 GB/s` (`0.07 ms`), `scan_compact 14.51 GB/s`, `scan_compact_light 17.08 GB/s` (`0.14 ms`), `scan_bitmasks 18.92 GB/s` (`0.13 ms`), `arena 0.39 GB/s`, `tape 2.92 GB/s` (`0.83 ms`), `flat_arena 0.91 GB/s`, `to_string 1.91 GB/s` (`1.27 ms`), `to_string_pretty 1.35 GB/s`, `lazy+choker 2.53 GB/s` (`0.96 ms`), `lazy-bm+choker 2.43 GB/s` (`1.00 ms`), `ondemand token 4.88 GB/s` (`0.50 ms`).
  - `tokenizer` (`1,507,611 B`): `scan 13.78 GB/s` (`0.11 ms`), `scan_compact 14.94 GB/s`, `scan_compact_light 17.57 GB/s` (`0.09 ms`), `scan_bitmasks 18.96 GB/s` (`0.08 ms`), `arena 0.22 GB/s`, `tape 2.46 GB/s` (`0.61 ms`), `flat_arena 0.79 GB/s`, `to_string 1.66 GB/s`, `lazy+choker 13.96 GB/s` (`0.11 ms`), `lazy-bm+choker 17.69 GB/s` (`0.09 ms`), `ondemand token 7.70 GB/s` (`0.20 ms`).
  - `config` (`23,784 B`): `scan 26.43 GB/s`, `scan_compact_light 16.99 GB/s`, `scan_bitmasks 18.30 GB/s`, `tape 4.03 GB/s` (`0.01 ms`), `flat_arena 0.86 GB/s`, `to_string 1.97 GB/s` (`0.01 ms`).
- **`tesla_bench` (`400,000` docs, `51.21 MB`, `std`):**
  - `1T NDJSON Tape`: `16.39 ms` (`3.12 GB/s`); `1T Scan NDJSON Tape`: `22.49 ms` (`2.28 GB/s`); `1T Scan NDJSON Lazy`: `11.78 ms` (`4.35 GB/s`).
  - `1T NibblePrefilter`: **`1.06 ms` (`48.24 GB/s`)**; `1T JsonMask + Choker`: `2.36 ms` (`21.74 GB/s`); `1T JsonMask + anchored id`: `2.23 ms` (`23.01 GB/s`); `1T JsonMask decides`: `2.22 ms` (`23.04 GB/s`); `1T JsonMask alt+class decides`: `4.60 ms` (`11.13 GB/s`, `8368` hits).
  - Manifest builds: per-doc `38.40 MB` (`4.60 ms` decode, `47.2 ms` build); block `.tvj` `75.2 KB` (`782` blocks, `0.021 ms` decode, `20.7 ms` build); clustered block `.tvj` `78.4 ms` (`785` blocks).
  - `1T PerDoc Pruned (uniform 1/200)`: `2.03 ms` (`25.19 GB/s`, `398000/400000` pruned); `1T PerDoc Pruned (burst)`: `1.60 ms` (`31.97 GB/s`); `1T Block-64K Query`: `2.75 ms` (`18.59 GB/s`); `1T Clustered-64K Query`: `0.08 ms` (`608.86 GB/s`, `780/785` pruned, `0.26 MB` read); `1T Clustered-64K OR Query`: `0.24 ms` (`217.06 GB/s`, `773/785` pruned, `0.68 MB` read).
- **`venturi_bench` (`400,000` docs, `46.40 MB`, `std`):**
  - `[E1]` Uniform `1/200`: `Tesla .tvj Block-64K` build `20.52 ms`, query `2.66 ms` (`100.0%` read); `Venturi Tier 2` build `11.27 ms`, query **`0.02 ms`**, `0.05 MB` (`0.11%`) read (`catalog 28.89 KB`); `ZoneMap MIN/MAX` `0.073 ms`, `0` bytes read.
  - `[E2]` Dense/Aggr: `1T Tape` `29.95 ms` (`1.55 GB/s`) vs `Venturi Tier 1 (30% strict)` `21.21 ms` (`2.19 GB/s`, `1.41x`), `(30% early-exit)` `20.05 ms` (`2.31 GB/s`, `1.49x`), `100% SUM` `16.44 ms` (`2.82 GB/s`, `1.82x`), `GROUP BY region` `21.96 ms` (`2.11 GB/s`, `1.36x`).
  - `[E3]` Syntax immunity (`20,000` pretty + `\u006fr` + shadow keys): `1.60 ms` (`2000` exact hits).
  - `[E4]` Single Giant Document (`36.39 MB`): `Tape` `17.80 ms` (`2.04 GB/s`) vs `Venturi Subtree Vaulting` **`2.77 ms`** (**`13.16 GB/s`**, **`6.44x vs Tape`**).
  - `[E5]` Lazy Cracking: crack 2 cols `3.77 ms` (`50` blobs), `query_lazy()` **`0.02 ms`**.
  - `[E6]` Hot Tail Append: append `0.001 ms`, hybrid query **`0.02 ms`** (`matched=2001`, `hot_tail_rows=2`).
- **`graph_bench` (`tanukijson::graph`, optional `graph` / `graph-simd` features):**
  - **`bpath-simd` (`--features graph-simd`, auto-detected `kernel: avx512`):**
    - Grid NDJSON (`50,176` nodes, `199,808` CSR arcs, `2.72 MiB`): zero-DOM Venturi -> `CsrGraph` **`4.85 ms`** (`561.46 MB/s`), `shortest_path` `1.507 ms`, `driving_distance (budget=800, 983 nodes)` **`0.019 ms`**, `k_nearest (k=500)` **`0.009 ms`**, `voronoi (64 seeds, full 50k graph, dial2)` **`1.968 ms`**, `od_cost_matrix_par (64×64 = 4,096 pairs)` **`12.41 ms`**.
    - GeoJSON `FeatureCollection` (`10,000` nodes, `39,600` arcs, `HaversineMetersInt`): ingest **`5.94 ms`**, 199-hop route **`0.281 ms`** (`21,087 m`).
    - `PackBuilder::add_ndjson_auto_clustered` (`40k` docs, `3.63 MiB`, `1/200` needle, zero `route_key`, `59` Voronoi clusters): build `16.23 ms`, query **`0.023 ms`** vs unclustered `0.144 ms` (**`6.3×`** faster), pruned **`71/82`** blocks (`86.6%`), read **`0.67 MiB`** vs `3.63 MiB` (**`-81.5%`** I/O).
  - **`bpath` (`--features graph`, portable, `kernel: portable`):**
    - Grid NDJSON ingest `4.78 ms` (`568.98 MB/s`), `shortest_path` `1.233 ms`, `driving_distance` `0.020 ms`, `k_nearest` `0.009 ms`, `voronoi` `1.709 ms`, `od_cost_matrix_par` `12.61 ms`; GeoJSON ingest `5.76 ms` / route `0.281 ms`; Auto-Voronoi build `19.55 ms`, query `0.025 ms` vs unclustered `0.180 ms` (`71/82` blocks pruned).

## Reproduce vs `simdjson` on Your Machine

Both harnesses (`scripts/simdjson-bench/simdjson_ref.cpp` and `scripts/simdjson-bench/tanuki_ref/src/main.rs`) auto-fetch upstream `simdjson` single-header sources and the 15 `simdjson-data` corpora into `target/simdjson-bench-deps`, verify identical result checksums/counts across every benchmark, and log full system details:

```bash
# Linux / macOS (writes target/bench_vs_simdjson_unix.txt)
./scripts/bench-vs-simdjson.sh           # optional: --compiler clang|gcc --threads N
```

```powershell
# Windows (writes target/bench_vs_simdjson_windows.txt)
.\scripts\bench-vs-simdjson-windows.ps1  # optional: -Compiler auto|clang|gcc|msvc -Threads N
```

**Harness fairness & methodology design:**
- **CPU backend naming:** `"icelake"` in `simdjson` output is `simdjson`'s internal name for its AVX-512BW/VBMI2/VPCLMULQDQ implementation, which it selects at runtime on AMD Zen 4 (Raphael / Ryzen 9 7950X3D) and Zen 5 CPUs as well as Intel Ice Lake+.
- **Cross-TU inlining parity:** `simdjson_ref` builds in single-TU unity mode (`-DBENCH_INCLUDE_SIMDJSON_CPP`, `-O3 -march=native`) to match Rust's `lto = "thin", codegen-units = 1`.
- **UTF-8 validation (`&[u8]` vs `&str`):** `tanuki_ref` measures UTF-8-validated `&[u8]` entry points (`parse_tape_bytes_into`, `scan_tokens_only_bytes_into` + UTF-8 check, `std::str::from_utf8` before `minify_into`/`TokenOndemand`/`LazyOndemand`) as primary apples-to-apples columns alongside pre-validated `&str` columns (`*_str`), and separates full Stage-1 token indexing (`s1_tok_u8`) from bitmask-only scanning (`s1_slim`).
- **Equal-thread pools:** Both binaries accept `--threads N` and benchmark persistent pre-warmed worker pools with pre-allocated per-worker parser state (`od_pool_mt` vs `tok_pool_mt_u8`) in addition to 1T baselines and `simdjson`'s built-in 2-thread `iterate_many` pipeline (`2t_pipe`).
- **Separated workload classes:** Suite 5 separates (A) full raw-JSON parsing of every line (`N5_PARSER`), (B) Tesla streaming byte-pattern prefiltering (`N5_TESLA_STREAM`) and indexed `.tvj` packs (`N5_TESLA_PACK`, reporting `build_ms` and `read_pct` explicitly), (C) Venturi Tier 2 pre-ingested columnar queries (`N5_VENTURI_T2`, reporting one-time `ingest_ms` explicitly), and (D) Tesla-Venturi hybrid queries (`N5_TESLA_VENTURI`, combining Venturi columnar `/status` pruning with Tesla `JsonSig512`/`JsonMask` filtering on `/msg`, plus lazy cracking vs full-parse `simdjson` `N5_HYBRID`). In `canada_coords`, both generic array traversal (`tok_gen`) and `for_each_f64_pair` (`tok_pair`) are reported.

## Head-to-Head vs Upstream `simdjson` (`v0.5.2`, Windows 11, AMD Ryzen 9 7950X3D, Zen 4 Raphael AVX-512)

> Measured natively on Microsoft Windows 11 Pro N (`10.0.26300`), AMD Ryzen 9 7950X3D (16 cores / 32 logical, Zen 4 Raphael, AVX-512), `rustc 1.100.1` (`lto=thin`, `codegen-units=1`, `RUSTFLAGS="-C target-cpu=native"`, `2026-12-18T08:39:33Z`, `HEAD 9b15b6a`, `threads=32`) vs upstream `simdjson` (`commit 0fd234a`, AVX-512 backend, `unity=1`, `clang++ 23.1.7 -O3 -DNDEBUG -std=c++20 -march=native -DSIMDJSON_THREADS_ENABLED=1 -DBENCH_INCLUDE_SIMDJSON_CPP`), collected via `.\scripts\bench-vs-simdjson-windows.ps1`.

### A. Single-Document Parser vs Parser (`&[u8]` UTF-8 validated vs `&str` pre-validated)

| Workload | `tanukijson` (`&[u8]`) | `tanukijson` (`&str`) | `simdjson` (`AVX-512`) | Speedup / Notes (`&[u8]` vs `&str`) |
| :--- | ---: | ---: | ---: | :--- |
| Stage 1 Structural Tokens (14-corpus geomean) | `15.69 GB/s` (`s1_tok_u8`) | **`18.67 GB/s`** (`s1_tok_str`) | `17.78 GB/s` | `0.88x` / **`1.05x`**; bitmasks only `s1_slim` **`20.12 GB/s`** |
| Full DOM Parse (14-corpus geomean, `Tape`) | `3.39 GB/s` (`tape_u8`) | **`3.63 GB/s`** (`tape_str`) | `3.43` padded / `2.90` unpad | `0.99x` / **`1.06x`** pad; **`1.17x`** / **`1.25x`** unpad; `flat_u8` `1.37 GB/s` |
| SIMD Minify (14-corpus geomean) | `20.42 GB/s` (`min_u8`) | **`38.62 GB/s`** (`min_str`) | `36.80 GB/s` | `0.55x` / **`1.05x`** (peaks `49.12` `numbers`, `47.71` `canada`) |
| Compact Serialize DOM (14-corpus geomean, `Tape`) | — | **`3.65 GB/s`** | `2.08 GB/s` (`string_builder`) | **`1.75x`** (**`14/14`**; peaks `12.08` `gsoc-2018`, `7.39` `github_events`, `6.44` `twitter`, `6.36` `citm`) |
| `distinct_user_id` (`twitter.json`, 115 IDs) | `5.73 GB/s` (`tok_u8`) | **`11.17 GB/s`** (`tok_str`) | `10.41 GB/s` (`od`) | `0.55x` / **`1.07x`**; `lazy_u8` `5.03`, `lazy_str` `9.38`, `tape_u8` `3.45` vs `dom` `4.54` |
| `top_tweet` (`twitter.json`) | `5.35 GB/s` (`tok_u8`) | `10.61 GB/s` (`tok_str`) | **`10.72 GB/s`** (`od`) | `0.50x` / `0.99x`; `lazy_u8` `4.70`, `lazy_str` `9.00`, `tape_u8` `3.66` vs `dom` `4.81` |
| `find_tweet` (`twitter.json`) | `7.01 GB/s` (`tok_u8`) | **`17.04 GB/s`** (`tok_str`) | `15.51 GB/s` (`od`) | `0.45x` / **`1.10x`** (`&str`); `lazy_str` `16.75`, `tape_u8` `3.99` vs `dom` `5.07` |
| `partial_tweets` (`twitter.json`, 100 docs) | `5.68 GB/s` (`tok_u8`) | **`10.69 GB/s`** (`tok_str`) | `10.51 GB/s` (`od`) | `0.54x` / **`1.02x`**; `lazy_u8` `3.79`, `lazy_str` `6.49`, `tape_u8` `3.13` vs `dom` `4.58` |
| JSON Pointer (`twitter` / `citm`) | `6.92` / `15.49` (`Lazy`) | **`16.68`** / **`19.32 GB/s`** (`Lazy`) | `10.49` / `17.55` (`od`) | `0.66x`/`0.88x` (**`1.59x`**/**`1.10x`** `&str`; `tok` `12.24`/`18.15` `&str`, `6.07`/`14.74` `&[u8]`) |
| `canada_coords` (`canada.json`, `55,563` pts) | `1.65` (`gen`) / **`2.05`** (`pair`) | `1.70` (`gen`) / **`2.11`** (`pair`) | `1.75 GB/s` (`od`, `dom` `1.56`) | **`1.17x`** (`&[u8]`) / **`1.21x`** (`&str`) via `for_each_f64_pair` (`gen` `0.94x`/`0.97x`; `lazy` `1.74`/`1.78` → `0.99x`/`1.02x`) |

> **Per-corpus `&[u8]` UTF-8 insight:** Inputs containing non-ASCII bytes (`twitter.json`, `random.json`) hit Rust's scalar `std::str::from_utf8` fallback in `&[u8]` mode (`s1_tok_u8` `7.35`/`4.81 GB/s`, `min_u8` `8.85`/`4.36 GB/s` vs `s1_tok_str` `18.37`/`17.97`, `min_str` `34.69`/`37.76`), whereas `simdjson` validates UTF-8 inside its AVX-512 Stage 1 loop.

### B. Multi-Document NDJSON Parser vs Parser (`&[u8]` UTF-8 validated, equal `32T` persistent pools)

| Workload | `tanukijson` `1T` | `tanukijson` `32T` Pool | `simdjson` `1T` | `simdjson` `2T` Pipe | `simdjson` `32T` Pool | Notes |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `amazon_cellphones_100x` (`27.77 MB`, `HashMap` merge) | **`5.47 GB/s`** (`tok`) | **`49.44 GB/s`** (`tok`) | `4.38` (`od`) / `3.75` (`dom`) | `4.84` (`od`) | `39.55` (`od`) / `34.33` (`dom`) | **`1.25x`** (`1T`) / **`1.25x`** (`32T`); `lazy` `4.19` (`1T`) / `44.42` (`32T`); `tok_1t_str` **`6.06`** |
| `ndjson_400k` full `SUM /latency_us` (`39.15 MB`) | `4.57` (`tok`) / `2.39` (`tape`) / `3.07` (`Venturi T1`) | **`47.77`** (`tok`) / `28.06` (`Venturi T1`) | `4.91` (`od`) / `2.16` (`dom`) | `5.05` (`od`) / `2.27` (`dom`) | `33.40 GB/s` (`od`) | **`1.43x`** (`32T` pool) |
| `ndjson_400k` selective `0.5%` (full parse, `CollectU64`) | `3.84 GB/s` (`tok`) | **`42.75 GB/s`** (`tok`) | `4.31 GB/s` (`od`) | — | `31.02 GB/s` (`od`) | **`1.38x`** (`32T` pool) |
| `ndjson_400k` selective agg (`0.5%` & `>5000`, full parse) | **`4.69 GB/s`** (`tok`) | **`47.96 GB/s`** (`tok`) | `4.64 GB/s` (`od`) | — | `32.21 GB/s` (`od`) | **`1.01x`** (`1T`) / **`1.49x`** (`32T` pool) |
| `ndjson_400k` hybrid `status=="ok" && msg.contains("nvme0")` | **`3.34 GB/s`** (`tok`) | **`36.24 GB/s`** (`tok`) | `2.98 GB/s` (`od`) | — | `24.84 GB/s` (`od`) | **`1.12x`** (`1T`) / **`1.46x`** (`32T` pool) |

### C. Tesla, Venturi Tier 2 & Tesla-Venturi Hybrid on `ndjson_400k` (Different Workload Classes)

| Layer / Mode | Query | Throughput | Setup / I/O Cost |
| :--- | :--- | ---: | :--- |
| `Tesla` Streaming (`JsonMask` strict `1T` / `32T`) | Selective `0.5%` | `16.91` / **`108.01 GB/s`** | `0 ms` build (`sel_fast_mt` **`113.91 GB/s`**) |
| `Tesla` Streaming (`JsonMask` strict `1T` / `32T`) | Selective agg (`0.5%` & `>5000`) | `16.95` / **`108.47 GB/s`** | `0 ms` build (`agg_fast_mt` **`111.49 GB/s`**) |
| `Tesla` Streaming (`JsonMask` + `LazyOndemand` `1T` / `32T`) | Hybrid (`status=="ok" && nvme0`) | `32.09` / **`134.05 GB/s`** | `0 ms` build (`nib_1t` **`45.90 GB/s`**) |
| `Tesla` `.tvj` PackStore (`Block-64K` / `Clustered-64K`) | Selective `0.5%` (`JsonSig512`) | `14.55` / **`194.62 GB/s`** | Build `15.56 ms` (`99.99%` read) / `33.22 ms` (**`0.51%` read**) |
| `VenturiStore` Tier 2 (pre-ingested `.tvs` stripes) | Selective `0.5%` / Agg | **`2,402.07`** / **`1,872.61 GB/s`** | One-time `ingest_ndjson`: **`7.85 ms`** (`4.98 GB/s`) |
| **`Tesla-Venturi` Hybrid** (`DictStr` `/status` + `JsonSig512` `/msg`) | Hybrid (`status=="ok" && nvme0`) | **`1,644.03 GB/s`** | **`0.34%` read** (`RawContains -> DictStr` lowering, **18.8×** vs `v0.4.0`); `open_lazy`: `21.32 ms` first / `4.36 GB/s` warm |

## Head-to-Head vs Upstream `simdjson` (CachyOS, AMD Ryzen 7 255, AVX-512)

> Measured sequentially on `CachyOS` (`Linux 7.3.8-1-cachyos x86_64`, `AMD Ryzen 7 255`, 5 cores / 10 threads, runtime-dispatched AVX-512, `tmpfs`) against upstream `simdjson` (`commit 0fd234a`, AVX-512 backend, `g++ 16.2.1 -O3 -DNDEBUG -std=c++20 -pthread`).

| Workload | `tanukijson` | `simdjson` (`AVX-512`) | Speedup / Notes |
| :--- | ---: | ---: | :--- |
| Stage 1 Structural Scan (14-corpus geomean) | **`17.17 GB/s`** (`s1_tok`) | `12.88 GB/s` | **`1.33x`** (`s1_slim` **`15.01 GB/s`**) |
| Full DOM Parse (14-corpus geomean) | **`3.32 GB/s`** (`Tape`) | `2.96 GB/s` (padded) | **`1.12x`** (**`1.23x`** vs unpadded `2.70`; wins `10/14` padded, `11/14` unpadded; peaks `6.25` `twitter`, `5.73` `apache_builds`, `5.70` `github_events`, `5.52` `update-center`; `FlatArena` `1.41 GB/s`) |
| SIMD Minify (14-corpus geomean) | **`31.40 GB/s`** | `21.89 GB/s` | **`1.43x`** (wins `13/14`; peaks `45.37` `numbers`, `43.84` `canada`, `38.29` `mesh`) |
| Compact Serialize DOM (14-corpus geomean) | **`3.75 GB/s`** (`Tape`) | `2.19 GB/s` (`string_builder`) | **`1.71x`** (wins `13/14`; peaks `8.92` `gsoc-2018`, `7.98` `apache_builds`, `7.74` `twitter`) |
| `distinct_user_id` (`twitter.json`, 115 IDs) | **`10.68 GB/s`** (`TokenOndemand`) / **`4.84`** (`Tape`) | `9.64 GB/s` (`ondemand`) / `4.72` (`dom`) | **`1.11x`** vs `od`, **`1.03x`** (`Tape` vs `dom`); `Lazy+Choker` `7.79` |
| `top_tweet` (`twitter.json`) | **`10.29 GB/s`** (`TokenOndemand`) / **`5.35`** (`Tape`) | `9.43 GB/s` (`ondemand`) / `4.79` (`dom`) | **`1.09x`** vs `od`, **`1.12x`** (`Tape` vs `dom`); `Lazy+Choker` `7.76` |
| `find_tweet` (`twitter.json`) | **`14.04 GB/s`** (`Lazy+Choker`) / **`6.34`** (`Tape`) | `13.61 GB/s` (`ondemand`) / `4.99` (`dom`) | **`1.03x`** vs `od`, **`1.27x`** (`Tape` vs `dom`); `TokenOndemand` `11.56` |
| `partial_tweets` (`twitter.json`, 100 docs) | **`9.77 GB/s`** (`TokenOndemand`) / `4.12` (`Tape`) | `9.30 GB/s` (`ondemand`) / `4.67` (`dom`) | **`1.05x`** vs `od` (`TokenOndemand::try_find_field` + `as_str_in`; `10.33`–`10.54 GB/s` peak) |
| JSON Pointer (`twitter` / `citm`) | **`13.71` / `15.53 GB/s`** | `9.60` / `14.95 GB/s` | **`1.43x` / `1.04x`** (`LazyOndemand::at_pointer`) |
| `canada_coords` (`canada.json`, `55,563` pts) | **`1.70 GB/s`** (`TokenOndemand::for_each_f64_pair`) | `1.69 GB/s` (`od`) / `1.40` (`dom`) | **`1.01x`** vs `od` (`1.71 GB/s` peak; `Lazy+Choker` `1.54`) |
| `amazon_cellphones_100x` (`27.77 MB` NDJSON) | **`6.01`** (`1T` `tok`) / **`13.32`** (`10T` `lazy_par`) | `4.48` (`1T`) / `6.67` (`thr`) | **`1.34x`** (`1T`) / **`2.00x`** (`10T`) unthrottled (`4.31`/`9.83` under thermal tail of full run) |
| `ndjson_400k` full `SUM` (`39.15 MB`) | **`8.86`** (`Venturi T1 10T`) / `4.66` (`tok_1t`) | `6.50` (`od_thr`) / **`4.71`** (`1T`) | **`1.36x`** (`10T`) unthrottled (`3.44`/`7.39` under thermal tail; `agg_fast_1t` **`18.24`** vs `4.34`) |
| `ndjson_400k` selective `0.5%` | **`73.86`** (`10T`) / **`16.29 GB/s`** (`1T` strict) | `17.70 GB/s` (`sel_16t`) / `4.42` (`1T`) | **`4.17x`** MT / **`3.69x`** `1T`; Tier 2 `VenturiStore` **`216.14`** (`sel`) / **`140.52 GB/s`** (`agg`) |

## Environment & Reproducibility

- **OS / CPU:** `CachyOS` (`Linux 7.3.8-1-cachyos x86_64`, KVM), `AMD Ryzen 7 255 w/ Radeon 780M Graphics` (`5` cores / `10` logical CPUs, runtime-dispatched x86_64 AVX-512BW/VBMI2/VPCLMULQDQ, `tmpfs` `/tmp`)
- **Toolchain:** `rustc 1.100.1 (20ddd0171 2026-11-25)`, `release` profile (`lto = "thin"`, `codegen-units = 1`)
- **Source Footprint (`src/**/*.rs`, `38` files):** `35,763` total LOC
- **Commands:**
  ```bash
  cargo run --release --example json_bench
  cargo run --release --example tesla_bench   # TANUKIJSON_ABLATE_{NGRAM,MASK,CLUSTER}=1
  ```

## Standard Corpora Reference

Measured on CachyOS (`AMD Ryzen 7 255`, x86_64 AVX-512BW/VBMI2, runtime-dispatched):

| Operation | Measured Throughput | Scope |
| :--- | :--- | :--- |
| `parse_tape_into` (DOM) | `8.01 GB/s` (`github_events`), `7.08 GB/s` (`gsoc-2018`), `6.97 GB/s` (`twitter`), `6.21 GB/s` (`update-center`) | 1T Stage 1 + 8B/word tape build |
| `TapeValue::to_json_string` | `10.68 GB/s` (`gsoc-2018`), `6.64 GB/s` (`github_events`), `6.61 GB/s` (`twitterescaped`) | Zero-scan borrowed strings + `dtoa` + `to_bcd8` |
| `minify_into` | `44.59 GB/s` (`numbers`), `38.30 GB/s` (`mesh.pretty`), `31.99 GB/s` (14-corpus geomean) | Raw-to-raw `VPCOMPRESSB` whitespace removal |
| `LazyOndemand::at_pointer` | `9.73` / `12.24 GB/s` (`twitter` / `citm_catalog`) | Slim bitmask seek + JSON Pointer |
| `ndjson_400k` (`10T`, unprefiltered) | `20.31 GB/s` (`parallel_ndjson_lazy`), `10.96 GB/s` (`parallel_ndjson_tape`) | Batched 16 KiB Stage 1 / reused `Tape` |
| `tesla` (`10T`, `400k` docs / `51.21 MB`) | `49.47 GB/s` (`JsonMask::decides`), `42.90 GB/s` (`JsonMask + extract`), `299.17 GB/s` (clustered `.tvj`) | Line/mask prefilters & 64 KiB pruned blocks |

## In-Repo `json_bench` (CachyOS, AMD Ryzen 7 255)

| Corpus | Size | `scan` (Stage 1) | `scan_bitmasks` | `tape` (reused) | `flat` (reused) | `to_string` | `lazy-bm+choker` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gltf` | `1,120,866 B` | `25.39 GB/s` (`0.04 ms`) | `16.50 GB/s` (`0.07 ms`) | `1.69 GB/s` (`0.66 ms`) | `0.60 GB/s` (`1.86 ms`) | `1.14 GB/s` (`0.98 ms`) | `4.00 GB/s` (`0.28 ms`) |
| `safetensors` | `2,435,097 B` | `24.54 GB/s` (`0.10 ms`) | `14.08 GB/s` (`0.17 ms`) | `2.29 GB/s` (`1.06 ms`) | `0.81 GB/s` (`3.01 ms`) | `1.40 GB/s` (`1.74 ms`) | `1.86 GB/s` (`1.31 ms`) |
| `tokenizer` | `1,507,611 B` | `23.67 GB/s` (`0.06 ms`) | `14.08 GB/s` (`0.11 ms`) | `2.21 GB/s` (`0.68 ms`) | `0.55 GB/s` (`2.76 ms`) | `1.32 GB/s` (`1.15 ms`) | `15.00 GB/s` (`0.10 ms`) |
| `config` | `23,784 B` | `23.50 GB/s` (`0.00 ms`) | `11.47 GB/s` (`0.00 ms`) | `3.61 GB/s` (`0.01 ms`) | `0.85 GB/s` (`0.03 ms`) | `1.42 GB/s` (`0.02 ms`) | `—` |

Additional `json_bench` stages (`arena` / `ondemand` / `to_string_pretty` / `scan_compact*`):
- `gltf`: `scan_compact` `11.05 GB/s`, `scan_compact_light` `8.05 GB/s`, `parse (arena)` `0.30 GB/s`, `to_string_pretty` `0.59 GB/s`, `ondemand skip` `0.92 GB/s`, `ondemand threed` `0.79 GB/s`, `ondemand lazy+choker` `3.01 GB/s`.
- `safetensors`: `scan_compact` `10.59 GB/s`, `scan_compact_light` `10.96 GB/s`, `parse (arena)` `0.28 GB/s`, `to_string_pretty` `0.85 GB/s`, `ondemand skip` `1.18 GB/s`, `ondemand safetensors` `0.71 GB/s`, `ondemand lazy+choker` `1.82 GB/s`.
- `tokenizer`: `scan_compact` `11.36 GB/s`, `scan_compact_light` `13.74 GB/s`, `parse (arena)` `0.16 GB/s`, `to_string_pretty` `1.09 GB/s`, `ondemand skip` `1.38 GB/s`, `ondemand safetensors` `1.25 GB/s`, `ondemand lazy+choker` `11.09 GB/s`.
- `config`: `scan_compact` `11.58 GB/s`, `scan_compact_light` `12.83 GB/s`, `parse (arena)` `0.55 GB/s`, `to_string_pretty` `1.08 GB/s`, `ondemand skip` `1.01 GB/s`.

## In-Repo `tesla_bench` (CachyOS, `400,000` docs, `51.21 MB`, `10` threads)

| Benchmark | Time | Throughput | Notes |
| :--- | ---: | ---: | :--- |
| `1T NDJSON Tape full parse` | `19.32 ms` | `2.65 GB/s` | Hoisted `for_each_ndjson_tape_batch` (16 KiB L1D windows) |
| `10T Parallel NDJSON Tape parse` | `4.67 ms` | `10.96 GB/s` | `parallel_ndjson_tape` (10T batched + reused `Tape`) |
| `10T Parallel NDJSON Lazy (OnDemand)` | `2.52 ms` | `20.31 GB/s` | `parallel_ndjson_lazy` + clean `KeyChoker` fast path |
| `10T NibblePrefilter (line-first)` | `1.56 ms` | `32.79 GB/s` | `Di = 200.0x`, `hits = 2000` |
| `10T JsonMask (mask-first) + Choker` | `1.21 ms` | `42.25 GB/s` | `hits = 2000` |
| `10T JsonMask + anchored id` | `1.19 ms` | `42.90 GB/s` | `hits = 2000` |
| `10T JsonMask decides (count only)` | `1.03 ms` | `49.47 GB/s` | `hits = 2000` |
| `10T JsonMask alt+class decides` | `1.62 ms` | `31.54 GB/s` | `hits = 8368` |
| `10T PerDoc Pruned (uniform 1/200)` | `4.39 ms` | `11.67 GB/s` | `398000/400000` pruned, `49.57 MB` read, `hits = 2000` |
| `10T PerDoc Pruned (clustered burst)` | `2.04 ms` | `25.12 GB/s` | `398000/400000` pruned, `0.26 MB` read, `hits = 2000` |
| `10T Block-64K Query (uniform)` | `2.06 ms` | `24.90 GB/s` | `1/782` pruned, `51.20 MB` read, `hits = 2000` |
| `10T Clustered-64K Query (uniform)` | `0.17 ms` | `299.17 GB/s` | `780/785` pruned, `0.26 MB` read, `hits = 2000` |
| `10T Clustered-64K OR Query (alt)` | `0.40 ms` | `129.43 GB/s` | `773/785` pruned, `0.68 MB` read, `hits = 5180` |

**Manifest Scaling:** per-doc `37.20 MB` (`400,000` locs, `3.41 ms` decode, `278.2 ms` build) -> block `72.9 KB` (`782` locs, `0.005 ms` decode, `1T 246.0 ms` / `10T 67.1 ms` build); clustered block build `1T 315.9 ms` / `10T 132.7 ms` (`785` locs).
