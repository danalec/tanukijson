# Benchmarks & Comparative Suite

All numbers below are from `v0.6.0` (`HEAD 0978288`) on `CachyOS` (`Linux 7.3.8-1-cachyos x86_64`), `AMD Ryzen 7 255 w/ Radeon 780M Graphics` (5 cores / 10 threads, runtime-dispatched AVX-512), `tmpfs`, `threads=10`.

## Head-to-Head vs Upstream simdjson (v0.6.0, CachyOS, AMD Ryzen 7 255, AVX-512)

> Measured sequentially on `CachyOS` (`Linux 7.3.8-1-cachyos x86_64`, `AMD Ryzen 7 255 w/ Radeon 780M Graphics`, 5 cores / 10 threads, runtime-dispatched AVX-512, `tmpfs`) against upstream `simdjson` (`commit 0fd234a`, AVX-512 backend, `unity=1`).
>
> - `Timestamp (UTC)`: `2026-12-18T13:24:36Z`
> - `OS`: `Linux 7.3.8-1-cachyos x86_64`
> - `CPU`: `AMD Ryzen 7 255 w/ Radeon 780M Graphics (10 logical)`
> - `rustc`: `rustc 1.100.1 (20ddd0171 2026-11-25)`
> - `cargo`: `cargo 1.100.1 (3acc79c0c 2026-11-05)`
> - `git HEAD`: `0978288`
> - `RUSTFLAGS`: `-C target-cpu=native`
> - `threads=10` (`TANUKI_ARCH|avx512=true|avx2=true|threads=10`, `SIMDJSON_IMPL=icelake|threads=10|unity=1`)
> - `simdjson commit`: `0fd234a`
> - `simdjson C++ compiler`: `clang++ (clang version 23.1.7)`
> - `simdjson C++ flags`: `-O3 -DNDEBUG -std=c++20 -march=native -pthread -DSIMDJSON_THREADS_ENABLED=1 -DBENCH_INCLUDE_SIMDJSON_CPP`

### A. Single-Document Parser vs Parser (`&[u8]` UTF-8 validated vs `&str` pre-validated)

| Workload | `tanukijson` (`&[u8]`) | `tanukijson` (`&str`) | `simdjson` (`AVX-512`) | Speedup / Notes (`&[u8]` vs `&str`) |
| :--- | ---: | ---: | ---: | :--- |
| Stage 1 Structural Tokens (14-corpus geomean) | **`14.27 GB/s`** (`s1_tok_u8`) | **`15.46 GB/s`** (`s1_tok_str`) | `13.25 GB/s` | **`1.08x`** / **`1.17x`**; bitmasks only `s1_slim` **`14.83 GB/s`** |
| Full DOM Parse (14-corpus geomean, `Tape`) | **`2.97 GB/s`** (`tape_u8`) | **`3.05 GB/s`** (`tape_str`) | `2.66` padded / `2.23` unpad | **`1.12x`** / **`1.15x`** pad; **`1.33x`** / **`1.37x`** unpad; `flat_u8` `1.17 GB/s` |
| SIMD Minify (14-corpus geomean) | `26.09 GB/s` (`min_u8`) | **`29.07 GB/s`** (`min_str`) | `26.46 GB/s` | `0.99x` / **`1.10x`** |
| Compact Serialize DOM (14-corpus geomean, `Tape`) | — | **`3.28 GB/s`** | `1.74 GB/s` (`string_builder`) | **`1.89x`** (**`13/14`**) |
| `distinct_user_id` (`twitter.json`, 115 IDs) | `6.84 GB/s` (`tok_u8`) | **`7.12 GB/s`** (`tok_str`) | `6.90 GB/s` (`od`) | `0.99x` / **`1.03x`**; `lazy_u8` `5.43`, `lazy_str` `6.18`, `tape_u8` `2.74` vs `dom` `3.15` |
| `top_tweet` (`twitter.json`) | `4.29 GB/s` (`tok_u8`) | `4.50 GB/s` (`tok_str`) | `9.40 GB/s` (`od`) | `0.46x` / `0.48x`; `lazy_u8` `5.57`, `lazy_str` `5.86` (`0.59x` / `0.62x`), `tape_u8` `3.13` vs `dom` `4.35` |
| `find_tweet` (`twitter.json`) | `10.07 GB/s` (`tok_u8`) | `10.88 GB/s` (`tok_str`) | `13.77 GB/s` (`od`) | `0.73x` / `0.79x`; `lazy_u8` `8.90`, `lazy_str` `9.92`, `tape_u8` `3.52` vs `dom` `4.41` |
| `partial_tweets` (`twitter.json`, 100 docs) | `6.01 GB/s` (`tok_u8`) | `8.97 GB/s` (`tok_str`) | `9.07 GB/s` (`od`) | `0.66x` / `0.99x`; `lazy_u8` `3.71`, `lazy_str` `3.92`, `tape_u8` `3.53` vs `dom` `4.16` |
| JSON Pointer (`twitter` / `citm`) | **`12.75`** / `14.95 GB/s` (`Lazy`) | **`13.76`** / `15.38 GB/s` (`Lazy`) | `9.07` / `15.41` (`od`) | **`1.41x`**/`0.97x` (`&[u8]`), **`1.52x`**/`1.00x` (`&str`; `tok` `8.89`/`15.52` → `0.98x`/`1.01x`, `9.65`/`15.88` → `1.06x`/`1.03x`) |
| `canada_coords` (`canada.json`, `55,563` pts) | **`1.74`** (`pair`) / `1.51` (`gen`) | **`1.75`** (`pair`) / `1.51` (`gen`) | `1.52 GB/s` (`od`, `dom` `1.40`) | **`1.14x`** (`&[u8]`) / **`1.15x`** (`&str`) via `for_each_f64_pair` (`gen` `0.99x`/`0.99x`; `lazy` `1.48`/`1.51` → `0.97x`/`0.99x`; `tape_u8` `1.38`) |

> **Fused Stage-1 UTF-8 validation:** `v0.6.0` fuses the Keiser-Lemire `AVX-512BW` state machine (`128B` inline `check_pair` + scalar `feed_ascii()`) directly into `json_scan`, so `&[u8]` inputs no longer pay a second scalar `std::str::from_utf8` pass. `&[u8]` leads `simdjson` AVX-512 on Stage 1 (`14.27` vs `13.25`), DOM (`2.97` vs `2.66` padded), and Serialize (`3.28` vs `1.74`, `13/14` corpora). `simdjson::minify()` skips UTF-8 validation, so `min_str` (`29.07 GB/s`, `1.10x`) is the apples-to-apples column; `min_u8` (`26.09 GB/s`) minifies and fully validates RFC 3629 in one pass. On-demand results split by query shape: JSON Pointer `twitter` wins via `LazyOndemand` (`1.41x` `&[u8]` / `1.52x` `&str`), `citm` is level (`0.97x` / `1.00x` `Lazy`, `1.01x` / `1.03x` `tok`), `canada_coords` wins `1.14x` / `1.15x` via `for_each_f64_pair`, while `simdjson` stays ahead on `top_tweet`, `find_tweet`, `partial_tweets`, and `distinct_user_id` (`&[u8]`).

#### 14-Corpus Per-File Breakdown (`GB/s`)

| Corpus | Bytes | `s1_tok_u8` | `s1_tok_str` | `s1_slim` | `tape_u8` | `tape_str` | `min_u8` | `min_str` | `ser` | `simdjson` `s1` | `dom` | `unpad` | `min` | `ser` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `apache_builds.json` | `127275` | `16.34` | `16.36` | `16.14` | `4.96` | `4.93` | `27.97` | `29.34` | `7.12` | `15.37` | `4.33` | `3.61` | `28.57` | `1.54` |
| `canada.json` | `2251051` | `17.87` | `18.32` | `19.01` | `1.56` | `1.55` | `38.14` | `40.66` | `1.01` | `15.47` | `1.49` | `1.37` | `37.34` | `0.54` |
| `citm_catalog.json` | `1727204` | `15.51` | `15.83` | `15.61` | `5.22` | `5.18` | `25.59` | `27.66` | `7.13` | `15.29` | `4.98` | `4.44` | `27.43` | `5.06` |
| `github_events.json` | `65132` | `16.25` | `15.87` | `15.64` | `5.87` | `5.91` | `18.42` | `19.40` | `5.92` | `16.14` | `5.18` | `4.62` | `31.32` | `4.41` |
| `gsoc-2018.json` | `3327831` | `13.91` | `13.18` | `11.95` | `4.29` | `4.30` | `20.43` | `23.10` | `6.41` | `18.60` | `6.56` | `5.92` | `31.55` | `6.61` |
| `instruments.json` | `220346` | `7.87` | `11.64` | `8.99` | `2.99` | `3.17` | `20.26` | `21.84` | `4.40` | `15.66` | `4.04` | `3.43` | `28.28` | `3.24` |
| `marine_ik.json` | `2983466` | `8.72` | `11.98` | `12.33` | `1.49` | `1.51` | `29.07` | `29.88` | `1.27` | `14.05` | `1.41` | `1.17` | `27.22` | `0.68` |
| `mesh.json` | `723597` | `16.55` | `16.97` | `18.76` | `1.25` | `1.25` | `31.70` | `35.24` | `1.10` | `11.03` | `1.08` | `0.90` | `19.47` | `0.62` |
| `mesh.pretty.json` | `1577353` | `18.17` | `18.53` | `19.30` | `2.41` | `2.43` | `31.27` | `35.14` | `2.41` | `11.45` | `1.83` | `1.57` | `20.10` | `1.34` |
| `numbers.json` | `150124` | `17.99` | `18.42` | `19.38` | `1.35` | `1.37` | `39.31` | `42.24` | `0.94` | `11.61` | `1.36` | `1.17` | `27.89` | `0.58` |
| `random.json` | `510476` | `11.46` | `15.73` | `15.89` | `3.76` | `4.16` | `16.79` | `26.49` | `3.68` | `8.60` | `2.77` | `1.84` | `21.28` | `1.50` |
| `twitter.json` | `631515` | `13.50` | `14.57` | `14.79` | `5.01` | `5.27` | `22.62` | `28.41` | `6.92` | `11.20` | `3.44` | `3.09` | `21.96` | `2.83` |
| `twitterescaped.json` | `562408` | `15.79` | `15.58` | `14.46` | `4.00` | `3.97` | `31.19` | `31.50` | `6.06` | `12.55` | `2.22` | `1.41` | `26.42` | `2.31` |
| `update-center.json` | `533178` | `15.67` | `15.53` | `10.49` | `2.98` | `3.54` | `24.22` | `25.77` | `3.98` | `12.09` | `2.59` | `2.28` | `27.51` | `1.74` |
| **`GEOMEAN`** | — | **`14.27`** | **`15.46`** | **`14.83`** | **`2.97`** | **`3.05`** | **`26.09`** | **`29.07`** | **`3.28`** | **`13.25`** | **`2.66`** | **`2.23`** | **`26.46`** | **`1.74`** |

`flat_u8` (`FlatArena`, reused) geomean: `1.17 GB/s`.

### B. Multi-Document NDJSON Parser vs Parser (`&[u8]` UTF-8 validated, equal `10T` persistent pools)

| Workload | `tanukijson` `1T` | `tanukijson` `10T` Pool | `simdjson` `1T` | `simdjson` `2T` Pipe | `simdjson` `10T` Pool | Notes |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `amazon_cellphones_100x` (`27.77 MB`, `HashMap` merge) | **`4.75 GB/s`** (`tok`) | **`28.44 GB/s`** (`tok`) | `3.99` (`od`) / `3.36` (`dom`) | `5.86` (`od`) | `19.46` (`od`) / `17.45` (`dom`) | **`1.19x`** (`1T`) / **`1.46x`** (`10T`); `lazy` `3.51` (`1T`) / `20.84` (`10T`); `tok_1t_str` **`5.22`** |
| `ndjson_400k` full `SUM /latency_us` (`39.15 MB`) | `3.55` (`tok`) / `1.97` (`tape`) / `2.48` (`Venturi T1`) | `16.00` (`tok`) / `11.34` (`Venturi T1`) | `4.25` (`od`) / `1.96` (`dom`) | `5.90` (`od`) / `2.11` (`dom`) | `18.16 GB/s` (`od`) | `0.84x` (`1T`) / `0.88x` (`10T`) |
| `ndjson_400k` selective `0.5%` (full parse, `CollectU64`) | `3.25 GB/s` (`tok`) | `14.72 GB/s` (`tok`) | `3.85 GB/s` (`od`) | — | `17.07 GB/s` (`od`) | `0.84x` (`1T`) / `0.86x` (`10T`) |
| `ndjson_400k` selective agg (`0.5%` & `>5000`, full parse) | `3.84 GB/s` (`tok`) | **`17.53 GB/s`** (`tok`) | `4.03 GB/s` (`od`) | — | `17.21 GB/s` (`od`) | `0.95x` (`1T`) / **`1.02x`** (`10T`) |
| `ndjson_400k` hybrid `status=="ok" && msg.contains("nvme0")` | `2.65 GB/s` (`tok`) | `12.22 GB/s` (`tok`) | `3.39 GB/s` (`od`) | — | `14.68 GB/s` (`od`) | `0.78x` (`1T`) / `0.83x` (`10T`; `hyb_cnt=4000`, `hyb_sum=20088000`) |

### C. Tesla, Venturi Tier 2 & Tesla-Venturi Hybrid on `ndjson_400k` (Different Workload Classes)

| Layer / Mode | Query | Throughput | Setup / I/O Cost |
| :--- | :--- | ---: | :--- |
| `Tesla` Streaming (`JsonMask` strict `1T` / `10T`) | Selective `0.5%` | `16.13` / **`62.27 GB/s`** | `0 ms` build (`sel_fast_mt` **`63.68 GB/s`**) |
| `Tesla` Streaming (`JsonMask` strict `1T` / `10T`) | Selective agg (`0.5%` & `>5000`) | `16.17` / **`71.30 GB/s`** | `0 ms` build (`agg_fast_mt` **`63.05 GB/s`**) |
| `Tesla` Streaming (`JsonMask` + `LazyOndemand` `1T` / `10T`) | Hybrid (`status=="ok" && nvme0`) | `28.15` / **`68.12 GB/s`** | `0 ms` build (`nib_1t` **`37.56 GB/s`**) |
| `Tesla` `.tvj` PackStore (`Block-64K` / `Clustered-64K`) | Selective `0.5%` (`JsonSig512`) | `15.14` / **`174.72 GB/s`** | Build `36.01 ms` (`99.99%` read) / `60.81 ms` (**`0.51%` read**) |
| `VenturiStore` Tier 2 (pre-ingested `.tvs` stripes) | Selective `0.5%` / Agg | **`2,421.70`** / **`1,963.33 GB/s`** | One-time `ingest_ndjson`: **`11.47 ms`** (`3.41 GB/s`) |
| **`Tesla-Venturi` Hybrid** (`DictStr` `/status` + `JsonSig512` `/msg`) | Hybrid (`status=="ok" && nvme0`) | **`1,786.17 GB/s`** | **`0.34%` read** (`RawContains -> DictStr` lowering); `open_lazy`: `26.00 ms` first / `3.78 GB/s` warm |

## In-Repo Engine Benchmarks (v0.6.0, CachyOS, AMD Ryzen 7 255, AVX-512)

> Measured on `CachyOS` (`Linux 7.3.8-1-cachyos x86_64`), `AMD Ryzen 7 255 w/ Radeon 780M Graphics` (10 logical), `rustc 1.100.1 (20ddd0171 2026-11-25)`, `cargo 1.100.1 (3acc79c0c 2026-11-05)`, `git HEAD 0978288`, `RUSTFLAGS="-C target-cpu=native"`, `Timestamp (UTC) 2026-12-18T13:27:12Z`, `release` profile (`lto = "thin"`, `codegen-units = 1`).

### `json_scan` (`throughput_probe`)

| Workload | Throughput | Iterations |
| :--- | ---: | ---: |
| `32KiB slim_1T` | `15061.3 MB/s` | `144589x`, `blocks 512` |
| `32KiB slim_MT` | `14730.2 MB/s` | `141410x`, `blocks 512` |
| `32KiB tok_MT` | `15452.4 MB/s` | `148344x`, `toks 4118` |
| `4MiB slim_1T` | `14979.8 MB/s` | `1124x`, `blocks 65536` |
| `4MiB slim_MT` | `15280.8 MB/s` | `1147x`, `blocks 65536` |
| `4MiB tok_MT` | `15144.8 MB/s` | `1136x`, `toks 524119` |

### `json_bench` (1T in-repo)

| Stage | `gltf` (`1,120,866 B`) | `safetensors` (`2,435,097 B`) | `tokenizer` (`1,507,611 B`) | `config` (`23,784 B`) |
| :--- | ---: | ---: | ---: | ---: |
| `scan` (stage 1) | `0.05 ms` / `24.13 GB/s` | `0.08 ms` / `30.31 GB/s` | `0.05 ms` / `30.17 GB/s` | `0.00 ms` / `27.59 GB/s` |
| `scan_compact` (reused) | `0.09 ms` / `11.99 GB/s` | `0.19 ms` / `12.83 GB/s` | `0.11 ms` / `13.35 GB/s` | `0.00 ms` / `11.52 GB/s` |
| `scan_compact_light` (reused) | `0.08 ms` / `14.25 GB/s` | `0.16 ms` / `15.17 GB/s` | `0.09 ms` / `15.88 GB/s` | `0.00 ms` / `14.39 GB/s` |
| `scan_bitmasks` (reused) | `0.07 ms` / `15.24 GB/s` | `0.16 ms` / `15.28 GB/s` | `0.10 ms` / `15.16 GB/s` | `0.00 ms` / `15.41 GB/s` |
| `parse (arena)` | `2.74 ms` / `0.41 GB/s` | `3.81 ms` / `0.64 GB/s` | `4.72 ms` / `0.32 GB/s` | `0.05 ms` / `0.50 GB/s` |
| `parse (tape, reused)` | `0.79 ms` / `1.42 GB/s` | `0.91 ms` / `2.68 GB/s` | `0.67 ms` / `2.25 GB/s` | `0.01 ms` / `3.59 GB/s` |
| `parse (flat_arena, reused)` | `2.19 ms` / `0.51 GB/s` | `2.91 ms` / `0.84 GB/s` | `2.12 ms` / `0.71 GB/s` | `0.03 ms` / `0.80 GB/s` |
| `to_string (compact)` | `0.94 ms` / `1.20 GB/s` | `0.96 ms` / `2.53 GB/s` | `0.68 ms` / `2.23 GB/s` | `0.01 ms` / `2.08 GB/s` |
| `to_string_pretty` | `1.41 ms` / `0.80 GB/s` | `1.48 ms` / `1.64 GB/s` | `0.81 ms` / `1.87 GB/s` | `0.01 ms` / `1.65 GB/s` |
| `adapter threed` / `adapter safetensors` | `2.78 ms` / `0.40 GB/s` | `5.45 ms` / `0.45 GB/s` | `4.66 ms` / `0.32 GB/s` | — |
| `ondemand skip (validate)` | `1.23 ms` / `0.91 GB/s` | `1.81 ms` / `1.34 GB/s` | `1.18 ms` / `1.27 GB/s` | `0.01 ms` / `1.60 GB/s` |
| `ondemand threed` / `ondemand safetensors` | `1.44 ms` / `0.78 GB/s` | `2.63 ms` / `0.93 GB/s` | `1.19 ms` / `1.27 GB/s` | — |
| `ondemand lazy+choker` | `0.31 ms` / `3.61 GB/s` | `1.17 ms` / `2.09 GB/s` | `0.13 ms` / `11.83 GB/s` | — |
| `ondemand lazy-bm+choker` | `0.23 ms` / `4.83 GB/s` | `1.02 ms` / `2.39 GB/s` | `0.11 ms` / `14.20 GB/s` | — |
| `ondemand token` | — | `0.57 ms` / `4.24 GB/s` | `0.25 ms` / `6.15 GB/s` | — |

Allocations (`alloc` / `peak-live`, MB):

| Stage | `gltf` | `safetensors` | `tokenizer` | `config` |
| :--- | ---: | ---: | ---: | ---: |
| `scan` (stage 1) | `0.3` / `0.3` | `0.6` / `0.6` | `0.4` / `0.4` | `0.0` / `0.0` |
| `parse (arena)` | `14.0` / `13.3` | `24.2` / `22.3` | `22.1` / `19.1` | `0.1` / `0.1` |
| `to_string (compact)` | `2.3` / `2.3` | `4.0` / `4.0` | `2.6` / `2.6` | `0.0` / `0.0` |
| `to_string_pretty` | `4.7` / `4.7` | `8.1` / `8.1` | `5.2` / `5.2` | `0.1` / `0.1` |
| `adapter threed` / `adapter safetensors` | `16.6` / `13.3` | `29.8` / `22.3` | `22.1` / `19.1` | — |
| `ondemand skip (validate)` | `6.3` / `5.6` | `13.7` / `12.2` | `8.5` / `7.5` | `0.1` / `0.1` |
| `ondemand threed` / `ondemand safetensors` | `6.3` / `5.6` | `13.7` / `12.2` | `8.5` / `7.5` | — |

`scan_compact`, `scan_compact_light`, `scan_bitmasks`, `parse (tape, reused)`, `parse (flat_arena, reused)`, and all `ondemand lazy*` stages report `0.0 MB` alloc / `0.0 MB` peak-live (reused buffers).

### `tesla_bench` (`400,000` docs, `51.21 MB`, `std`)

> `gates: uniform=2000, burst=2000, alt+class=8368; ablations: ngram=false mask=false cluster=false`

| Benchmark | Time | Throughput | Notes |
| :--- | ---: | ---: | :--- |
| `1T NDJSON Tape full parse` | `20.49 ms` | `2.50 GB/s` | Full parse |
| `1T Scan NDJSON Tape parse` | `29.44 ms` | `1.74 GB/s` | Stage 1 + tape |
| `1T Scan NDJSON Lazy (OnDemand)` | `12.33 ms` | `4.15 GB/s` | Lazy |
| `1T NibblePrefilter (line-first)` | **`1.85 ms`** | **`27.66 GB/s`** | `Di = 200.0x`, `hits = 2000` |
| `1T JsonMask (mask-first) + Choker` | `2.69 ms` | `19.04 GB/s` | `hits = 2000` |
| `1T JsonMask + anchored id` | `2.47 ms` | `20.76 GB/s` | `hits = 2000` |
| `1T JsonMask decides (count only)` | `2.62 ms` | `19.54 GB/s` | `hits = 2000` |
| `1T JsonMask alt+class decides` | `5.33 ms` | `9.62 GB/s` | `hits = 8368` |
| `1T PerDoc Pruned (uniform 1/200)` | `1.68 ms` | `30.52 GB/s` | `398000/400000` pruned, `0.26 MB` read, `hits = 2000` |
| `1T PerDoc Pruned (clustered burst)` | `1.31 ms` | `39.17 GB/s` | `398000/400000` pruned, `0.26 MB` read, `hits = 2000` |
| `1T Block-64K Query (uniform)` | `2.63 ms` | `19.47 GB/s` | `1/782` pruned, `51.20 MB` read, `hits = 2000` |
| `1T Clustered-64K Query (uniform)` | `0.09 ms` | `570.93 GB/s` | `780/785` pruned, `0.26 MB` read, `hits = 2000` |
| `1T Clustered-64K OR Query (alt)` | `0.28 ms` | `184.56 GB/s` | `773/785` pruned, `0.68 MB` read, `hits = 5180` |

**Manifest Scaling:** per-doc `38.40 MB` (`400000` docs, decode `4.52 ms`, build `64.2 ms`) -> block `75.2 KB` (`782` blocks, decode `0.007 ms`, build `32.6 ms`); clustered block build `95.4 ms` (`785` blocks).

### `venturi_bench` (`std`)

> `ablations: soa=false vault=false zonemap=false esc_gate=false`

- **`[E1]` Uniform `1/200` (`400000` docs, `46.40 MB`, NO clustering):** `Tesla .tvj Block-64K` build `35.86 ms`, query `2.57 ms`, read `46.40 MB` (`100.0%`); `Venturi Tier 2 Stripes` build `15.34 ms`, query **`0.01 ms`**, read `0.05 MB` (`0.11%`), `catalog 28.89 KB`; `Venturi ZoneMap MIN/MAX` `0.033 ms`, read `0` bytes.
- **`[E2]` Dense Scan (30%), Full Aggregation (100%) & GROUP BY:** `Tape 1T full parse` `34.38 ms` (`1.35 GB/s`); `Venturi Tier 1 (30% strict)` `26.47 ms` (`1.75 GB/s`, `1.30x` vs Tape); `Venturi Tier 1 (30% early-exit)` `24.65 ms` (`1.88 GB/s`, `1.39x` vs Tape); `Venturi Tier 1 (100% SUM)` `21.04 ms` (`2.21 GB/s`, `1.63x` vs Tape); `Venturi Tier 1 (GROUP BY region)` `26.81 ms` (`1.73 GB/s`, `1.28x` vs Tape).
- **`[E3]` Syntax Immunity (`20000` pretty objs, `\u006fr` + shadow keys):** `1.85 ms` (`exact hits=2000`).
- **`[E4]` Single Giant Document (`36.39 MB`):** `Tape full parse` `13.88 ms` (`2.62 GB/s`) vs `Venturi Subtree Vaulting` **`4.15 ms`** (**`8.77 GB/s`**, **`3.35x` vs Tape**).
- **`[E5]` Lazy Cracking on `400000` docs (`46.40 MB` raw):** crack 2 cols (`/status`, `/id`) `5.01 ms` (`50` blobs), `query_lazy()` **`0.02 ms`**.
- **`[E6]` Hot Tail Append:** append `0.001 ms`, hybrid query (stripes + hot tail) **`0.02 ms`**, `matched=2001` (`hot_tail_rows=2`).

### `graph_bench` (`tanukijson::graph`, optional `graph` / `graph-simd` features)

**`bpath-simd` (`--features graph-simd`, `kernel: avx512`):**

- Grid NDJSON (`50176` nodes, `99904` undirected edges, `2.72 MiB`): zero-DOM Venturi -> `CsrGraph` **`6.77 ms`** (`402.16 MB/s`), `199808` CSR arcs; `shortest_path (0 -> 50175)` `1.885 ms/query` (`cost = 12755`); `driving_distance (budget=800)` **`0.020 ms/query`** (`983` nodes settled); `k_nearest (k=500)` **`0.011 ms/query`**; `voronoi (64 seeds, full 50k graph)` **`1.953 ms/query`** (`executor: dial2`); `od_cost_matrix_par (64x64 = 4096 pairs, budget=4000)` **`9.45 ms`** (`1536` reachable).
- GeoJSON `FeatureCollection` (`0.43 MiB`, `10000` nodes, `39600` arcs): ingest **`5.32 ms`**, route **`0.278 ms`** (`21087 m`, `199` hops).
- Tesla Voronoi Auto-Clustering (`40k` docs, `3.63 MiB`, `1/200` rare needle, `59` Voronoi clusters): unclustered build `2.63 ms`, query `0.143 ms`, `hits=200`, pruned `0/58` blocks, read `3.63 MiB`; auto-Voronoi build `23.30 ms`, query **`0.043 ms`**, `hits=200`, pruned **`71/82`** blocks, read **`0.67 MiB`** (`-81.5%` I/O).

**`bpath` (`--features graph`, portable, `kernel: portable`):**

- Grid NDJSON: zero-DOM Venturi -> `CsrGraph` `9.54 ms` (`285.12 MB/s`), `199808` CSR arcs; `shortest_path` `1.503 ms/query` (`cost = 12755`); `driving_distance` `0.027 ms/query` (`983` nodes settled); `k_nearest` `0.011 ms/query`; `voronoi` `1.707 ms/query` (`dial2`); `od_cost_matrix_par` `9.18 ms` (`1536` reachable).
- GeoJSON `FeatureCollection`: ingest `5.48 ms`, route `0.329 ms` (`21087 m`, `199` hops).
- Tesla Voronoi Auto-Clustering: unclustered build `4.43 ms`, query `0.183 ms`, pruned `0/58` blocks, read `3.63 MiB`; auto-Voronoi build `28.36 ms`, query `0.031 ms`, pruned `71/82` blocks, read `0.67 MiB`.

## Reproduce vs simdjson on Your Machine

Both harnesses (`scripts/simdjson-bench/simdjson_ref.cpp` and `scripts/simdjson-bench/tanuki_ref/src/main.rs`) auto-fetch upstream `simdjson` single-header sources and the 15 `simdjson-data` corpora into `target/simdjson-bench-deps`, verify identical result checksums/counts across every benchmark, and log full system details:

```bash
# Linux / macOS (writes target/bench_vs_simdjson_unix.txt)
./scripts/bench-vs-simdjson.sh           # optional: --compiler clang|gcc --threads N
```

In-repo engine benchmarks:

```bash
cargo run --release --example json_bench
cargo run --release --example tesla_bench     # TANUKIJSON_ABLATE_{NGRAM,MASK,CLUSTER}=1
cargo run --release --example venturi_bench
cargo run --release --example graph_bench --features graph-simd
cargo run --release --example graph_bench --features graph
```

**Harness fairness & methodology design:**

- **CPU backend naming:** `"icelake"` in `simdjson` output is `simdjson`'s internal name for its AVX-512BW/VBMI2/VPCLMULQDQ implementation, which it selects at runtime on AMD Zen 4 and Zen 5 CPUs as well as Intel Ice Lake+.
- **Cross-TU inlining parity:** `simdjson_ref` builds in single-TU unity mode (`-DBENCH_INCLUDE_SIMDJSON_CPP`, `-O3 -march=native`) to match Rust's `lto = "thin", codegen-units = 1`.
- **UTF-8 validation (`&[u8]` vs `&str`):** `tanuki_ref` measures UTF-8-validated `&[u8]` entry points (`parse_tape_bytes_into`, `minify_bytes_checked_into`, `TokenOndemand::from_bytes`, `LazyOndemand::from_bytes`) as primary apples-to-apples columns alongside pre-validated `&str` columns (`*_str`), and separates full Stage-1 token indexing (`s1_tok_u8`) from bitmask-only scanning (`s1_slim`). Since `v0.6.0` the Keiser-Lemire `AVX-512BW` / `AVX2` / `NEON` / 64-bit SWAR UTF-8 state machine is fused directly into Stage 1 (`json_scan`), so `&[u8]` entry points validate UTF-8 in the same pass as structural tokenization instead of paying a second scalar pass.
- **Equal-thread pools:** Both binaries accept `--threads N` and benchmark persistent pre-warmed worker pools with pre-allocated per-worker parser state (`od_pool_mt` vs `tok_pool_mt_u8`) in addition to 1T baselines and `simdjson`'s built-in 2-thread `iterate_many` pipeline (`2t_pipe`).
- **Separated workload classes:** Suite 5 separates (A) full raw-JSON parsing of every line (`N5_PARSER`), (B) Tesla streaming byte-pattern prefiltering (`N5_TESLA_STREAM`) and indexed `.tvj` packs (`N5_TESLA_PACK`, reporting `build_ms` and `read_pct` explicitly), (C) Venturi Tier 2 pre-ingested columnar queries (`N5_VENTURI_T2`, reporting one-time `ingest_ms` explicitly), and (D) Tesla-Venturi hybrid queries (`N5_TESLA_VENTURI`, combining Venturi columnar `/status` pruning with Tesla `JsonSig512`/`JsonMask` filtering on `/msg`, plus lazy cracking vs full-parse `simdjson` `N5_HYBRID`). In `canada_coords`, both generic array traversal (`tok_gen`) and `for_each_f64_pair` (`tok_pair`) are reported.

## Environment & Reproducibility

- **OS / CPU:** `CachyOS` (`Linux 7.3.8-1-cachyos x86_64`), `AMD Ryzen 7 255 w/ Radeon 780M Graphics` (`5` cores / `10` logical CPUs, runtime-dispatched x86_64 AVX-512BW/VBMI2/VPCLMULQDQ, `tmpfs` `/tmp`)
- **Toolchain:** `rustc 1.100.1 (20ddd0171 2026-11-25)`, `cargo 1.100.1 (3acc79c0c 2026-11-05)`, `release` profile (`lto = "thin"`, `codegen-units = 1`), `RUSTFLAGS="-C target-cpu=native"`
- **Git HEAD:** `0978288`
- **Source Footprint (`src/**/*.rs`):** `44` files, `46751` LOC
- **Commands:**
  ```bash
  ./scripts/bench-vs-simdjson.sh
  cargo run --release --example json_bench
  cargo run --release --example tesla_bench   # TANUKIJSON_ABLATE_{NGRAM,MASK,CLUSTER}=1
  cargo run --release --example venturi_bench
  cargo run --release --example graph_bench --features graph-simd
  ```
