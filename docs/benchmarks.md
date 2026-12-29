# Benchmarks & Comparative Suite

All numbers below are from `v0.10.0` (`bpath-simd v0.3.0` + built-in zero-dep `tanukijson::codec` + Fredkin `BitmaskPredicateTape` / Kleene dual-rail pruning + Bonsai-2 `WH-D` `Soft-L1 CSA64` + `SV-GJK++` `48 B` `DSS` + Zen 4 AVX-512BW `SharedBigram23` / `strip_jsonc_avx512` / pre-Rule-0 `TeslaDocReject` / late-strip JSONC NDJSON) on bare-metal `CachyOS` (`Linux 7.3.8-1` / `7.4.0-6-cachyos x86_64`), `AMD Ryzen 7 255 w/ Radeon 780M Graphics` (5 cores / 10 threads, runtime-dispatched AVX-512BW), `tmpfs`, `threads=10`.

## v0.9.0 Bare-Metal Zen 4 A/B Gains (Baseline → `v0.9.0`)

> Measured back-to-back on bare-metal `CachyOS` (`AMD Ryzen 7 255`, AVX-512BW, 10 threads, `tmpfs`, `RUSTFLAGS="-C target-cpu=native"`, `lto = "thin"`, `codegen-units = 1`) with 100% checksum parity across every row:

| Workload | Baseline | `v0.9.0` | Speedup |
| :--- | ---: | ---: | ---: |
| `AdaptiveQuery` 200×64 KiB monolithic JSONC (`rare` / `sparse 5%`) | `24.34` / `23.62 ms` (`0.55 GB/s`) | **`0.561`** / **`0.525 ms`** (**`23.4–25.0 GB/s`**) | **`43.4x`** / **`45.0x`** |
| `AdaptiveQuery` 200×64 KiB monolithic JSON (`rare` / `sparse 5%`) | `12.11` / `12.09 ms` (`1.08 GB/s`) | **`0.530`** / **`0.640 ms`** (**`24.8–20.5 GB/s`**) | **`22.8x`** / **`18.9x`** |
| `JsonMask::any_literal` 2-arm / 3-arm (`96 MB` rare `find_first`) | `10.03` / `13.58 ms` (`10.0` / `7.4 GB/s`) | **`4.12`** / **`3.87 ms`** (**`24.4`** / **`26.1 GB/s`**) | **`2.43x`** / **`3.51x`** |
| `JsonMask::any_literal` 2-arm / 3-arm (`96 MB` sparse lines) | `9.42` / `13.22 ms` (`10.7` / `7.6 GB/s`) | **`4.16`** / **`5.31 ms`** (**`24.2`** / **`18.9 GB/s`**) | **`2.27x`** / **`2.49x`** |
| `strip_jsonc_in_place` (`16 MB` JSONC, AVX-512BW `vpshufb` vs AVX2) | `15.70 ms` (`1.07 GB/s`) | **`8.35 ms`** (**`2.01 GB/s`**) | **`1.88x`** |
| `is_jsonc_candidate` (`16 MB`, branchless `prefix_xor` AVX-512BW) | `7.22 ms` (`2.32 GB/s`) | **`1.57 ms`** (**`10.72 GB/s`**) | **`4.61x`** |
| `par_for_each_matching_line_with_options` (`64 MB` NDJSON `rare` / `sparse`, numbered `10T`) | `4.79` / `6.16 ms` (`14.0` / `10.9 GB/s`) | **`1.30`** / **`2.86 ms`** (**`51.8`** / **`23.5 GB/s`**) | **`3.70x`** / **`2.16x`** |
| `AdaptiveQuery` `64 MB` JSONC NDJSON `sparse 0.5%` late-strip (`1T` / `10T`) | `72.44` / `68.60 ms` (`0.93` / `0.98 GB/s`) | **`7.86`** / **`4.69 ms`** (**`8.54`** / **`14.32 GB/s`**) | **`9.22x`** / **`14.64x`** |

## Head-to-Head vs Upstream simdjson (v0.9.0, CachyOS, AMD Ryzen 7 255, AVX-512)

> Measured sequentially on `CachyOS` (`Linux 7.3.8-1-cachyos x86_64`, `AMD Ryzen 7 255 w/ Radeon 780M Graphics`, 5 cores / 10 threads, runtime-dispatched AVX-512, `tmpfs`) against upstream `simdjson` (`commit 0fd234a`, AVX-512 backend, `unity=1`).
>
> - `Timestamp (UTC)`: `2026-12-19T19:10:26Z` (cold pass; Suite 5 peak accelerators also verified in warm/initial passes on the same session)
> - `OS`: `Linux 7.3.8-1-cachyos x86_64`
> - `CPU`: `AMD Ryzen 7 255 w/ Radeon 780M Graphics (10 logical)`
> - `rustc`: `rustc 1.100.1 (20ddd0171 2026-11-25)`
> - `cargo`: `cargo 1.100.1 (3acc79c0c 2026-11-05)`
> - `RUSTFLAGS`: `-C target-cpu=native`
> - `threads=10` (`TANUKI_ARCH|avx512=true|avx2=true|threads=10`, `SIMDJSON_IMPL=icelake|threads=10|unity=1`)
> - `simdjson commit`: `0fd234a`
> - `simdjson C++ compiler`: `clang++ (clang version 23.1.7)`
> - `simdjson C++ flags`: `-O3 -DNDEBUG -std=c++20 -march=native -pthread -DSIMDJSON_THREADS_ENABLED=1 -DBENCH_INCLUDE_SIMDJSON_CPP`

### A. Single-Document Parser vs Parser (`&[u8]` UTF-8 validated vs `&str` pre-validated)

| Workload | `tanukijson` (`&[u8]`) | `tanukijson` (`&str`) | `simdjson` (`AVX-512`) | Speedup / Notes (`&[u8]` vs `&str`) |
| :--- | ---: | ---: | ---: | :--- |
| Stage 1 Structural Tokens (14-corpus geomean) | **`14.11 GB/s`** (`s1_tok_u8`) | **`15.09 GB/s`** (`s1_tok_str`) | `13.91 GB/s` | **`1.01x`** / **`1.08x`** (`s1_slim`: `14.56 GB/s`) |
| Full DOM Parse (14-corpus geomean, `Tape`) | **`2.75 GB/s`** (`tape_u8`) | **`2.81 GB/s`** (`tape_str`) | `2.73` padded / `2.30` unpad | **`1.01x`** / **`1.03x`** pad; **`1.20x`** / **`1.22x`** unpad; `flat_u8` `1.10 GB/s` |
| SIMD Minify (14-corpus geomean) | `24.78 GB/s` (`min_u8`) | **`28.35 GB/s`** (`min_str`) | `27.64 GB/s` | `0.90x` / **`1.03x`** |
| Compact Serialize DOM (14-corpus geomean, `Tape`) | — | **`3.46 GB/s`** | `1.91 GB/s` (`string_builder`) | **`1.81x`** (2-way software-pipelined `write_f64_pair_ptr`) |
| `distinct_user_id` (`twitter.json`, 115 IDs) | `8.75 GB/s` (`tok_u8`) | `9.43 GB/s` (`tok_str`) | `9.56 GB/s` (`od`, `od_ptr` `8.72`) | `0.92x` / `0.99x`; `lazy_u8` `7.94`, `lazy_str` `8.35`, `tape_u8` `3.98` vs `dom` `4.43` |
| `top_tweet` (`twitter.json`) | `8.97 GB/s` (`tok_u8`) | **`9.65 GB/s`** (`tok_str`) | `9.51 GB/s` (`od`) | `0.94x` / **`1.01x`**; `lazy_u8` `7.60`, `lazy_str` `7.94`, `tape_u8` `4.45` vs `dom` `4.47` |
| `find_tweet` (`twitter.json`) | `13.67 GB/s` (`tok_u8`) | **`15.06 GB/s`** (`tok_str`) | `13.74 GB/s` (`od`) | `0.99x` / **`1.10x`**; `lazy_u8` `12.20`, `lazy_str` `13.57`, `tape_u8` **`5.16`** vs `dom` `4.62` |
| `partial_tweets` (`twitter.json`, 100 docs) | `8.39 GB/s` (`tok_u8`) | `9.22 GB/s` (`tok_str`) | `9.32 GB/s` (`od`) | `0.90x` / `0.99x`; `lazy_u8` `5.73`, `lazy_str` `5.75`, `tape_u8` `3.50` vs `dom` `4.31` |
| JSON Pointer (`twitter` / `citm`) | **`12.05`** (`lazy`) / **`15.10 GB/s`** (`tok`) | **`13.37`** (`lazy`) / **`15.80 GB/s`** (`tok`) | `8.70` / `14.39` (`od`) | **`1.39x`**/**`1.05x`** (`&[u8]`), **`1.54x`**/**`1.10x`** (`&str`) |
| `canada_coords` (`canada.json`, `55,563` pts) | **`1.80`** (`pair`) / `1.50` (`gen`) | **`1.77`** (`pair`) / `1.52` (`gen`) | `1.43 GB/s` (`od`, `dom` `1.31`) | **`1.26x`** (`&[u8]`) / **`1.24x`** (`&str`) via `for_each_f64_pair` |

#### 14-Corpus Per-File Breakdown (`GB/s`)

| Corpus | Bytes | `s1_tok_u8` | `s1_tok_str` | `s1_slim` | `tape_u8` | `tape_str` | `flat_u8` | `min_u8` | `min_str` | `ser` | `simdjson` `s1` | `dom` | `unpad` | `min` | `ser` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `apache_builds.json` | `127275` | `16.22` | `16.94` | `15.76` | `4.78` | `4.83` | `1.56` | `25.92` | `28.46` | `7.13` | `15.32` | `4.34` | `3.66` | `28.93` | `1.46` |
| `canada.json` | `2251051` | `17.27` | `18.00` | `18.70` | `1.51` | `1.48` | `0.76` | `36.87` | `40.65` | `1.17` | `15.35` | `1.47` | `1.37` | `36.64` | `0.55` |
| `citm_catalog.json` | `1727204` | `15.66` | `15.68` | `15.47` | `3.34` | `3.41` | `1.24` | `15.97` | `19.38` | `5.08` | `15.43` | `5.17` | `4.57` | `27.55` | `5.12` |
| `github_events.json` | `65132` | `11.09` | `8.21` | `10.93` | `4.44` | `4.49` | `1.54` | `19.86` | `21.08` | `5.52` | `16.11` | `5.24` | `4.34` | `30.83` | `4.42` |
| `gsoc-2018.json` | `3327831` | `13.36` | `13.94` | `8.89` | `4.20` | `4.48` | `2.44` | `21.86` | `22.51` | `6.48` | `18.80` | `6.70` | `6.37` | `30.90` | `6.75` |
| `instruments.json` | `220346` | `11.42` | `14.04` | `7.37` | `4.43` | `4.28` | `1.48` | `25.93` | `27.79` | `6.14` | `15.58` | `4.02` | `3.47` | `28.50` | `3.60` |
| `marine_ik.json` | `2983466` | `15.30` | `15.73` | `11.21` | `1.49` | `1.52` | `0.63` | `27.99` | `30.91` | `1.47` | `14.78` | `1.57` | `1.35` | `29.11` | `0.95` |
| `mesh.json` | `723597` | `16.80` | `16.51` | `8.75` | `1.22` | `1.19` | `0.58` | `29.26` | `33.62` | `1.24` | `14.74` | `1.41` | `1.14` | `27.94` | `0.82` |
| `mesh.pretty.json` | `1577353` | `17.08` | `17.92` | `11.59` | `2.27` | `2.29` | `1.19` | `30.37` | `33.98` | `2.67` | `11.06` | `1.79` | `1.40` | `19.50` | `1.37` |
| `numbers.json` | `150124` | `17.87` | `18.61` | `11.92` | `1.23` | `1.26` | `0.74` | `39.00` | `42.68` | `1.24` | `9.37` | `0.86` | `0.93` | `28.20` | `0.61` |
| `random.json` | `510476` | `11.57` | `15.50` | `7.81` | `3.84` | `4.06` | `1.04` | `16.57` | `29.90` | `3.97` | `8.85` | `2.07` | `1.31` | `19.15` | `1.34` |
| `twitter.json` | `631515` | `14.75` | `15.94` | `8.60` | `5.10` | `5.29` | `1.75` | `17.33` | `20.94` | `5.17` | `10.92` | `3.34` | `2.91` | `21.11` | `2.85` |
| `twitterescaped.json` | `562408` | `11.93` | `11.81` | `6.40` | `2.77` | `2.61` | `1.03` | `22.70` | `18.10` | `3.72` | `11.75` | `2.09` | `1.43` | `35.78` | `3.66` |
| `update-center.json` | `533178` | `12.01` | `11.91` | `6.16` | `3.24` | `3.07` | `0.92` | `23.25` | `25.23` | `4.13` | `15.41` | `3.58` | `3.03` | `38.74` | `2.42` |
| **`GEOMEAN`** | — | **`14.25`** | **`14.75`** | `10.11` | **`2.79`** | **`2.81`** | `1.11` | `24.31` | `27.29` | **`3.30`** | `13.51` | `2.65` | `2.23` | `28.18` | `1.93` |

#### Suite 4 (`Q4`) Detailed On-Demand & Query Breakdown (`GB/s`)

| Query (`Q4`) | `tok_u8` | `tok_str` | `lazy_u8` | `lazy_str` | `tape_u8` | `simdjson` `od` | `simdjson` `dom` | Verified Output / Notes |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `distinct_user_id` | `6.51` | `6.97` | `5.65` | `6.26` | `2.73` | `9.53` (`od_ptr`: `8.50`) | `4.39` | `count=115`, `raw=173` |
| `top_tweet` | `8.71` | **`9.56`** | `4.13` | `7.71` | **`4.51`** | `9.53` | `4.48` | `rt=58`, `sn=anime_toshiden1`, `txt_fnv=2655269078000344935` |
| `find_tweet` | `13.47` | **`15.21`** | `12.18` | `13.23` | **`5.19`** | `13.88` | `4.62` | `txt_fnv=2655269078000344935` (`1.10x` `&str`) |
| `partial_tweets` | `8.79` | **`9.18`** | `5.59` | `5.89` | `3.60` | `9.07` | `4.28` | `cnt=100`, `chk=16729201103050050393` (`1.01x` `&str`) |
| `at_pointer` (`twitter`) | `9.10` | **`10.00`** | **`12.17`** | **`13.18`** | — | `9.32` | — | `tw_sn=2no38mae` (`1.31x` `&[u8]` / `1.41x` `&str` `lazy`) |
| `at_pointer` (`citm`) | `15.32` | **`15.65`** | `15.16` | `15.19` | — | `15.54` | — | `citm=1er balcon jardin` (`1.01x` `&str`) |
| `canada_coords` | **`1.81`** (`pair`) / `1.53` (`gen`) | **`1.80`** (`pair`) / `1.51` (`gen`) | `1.48` | `1.52` | `1.35` | `1.57` | `1.41` | `pts=55563`, `sum=-1265531.109` (`1.15x` `pair`) |

### B. Multi-Document NDJSON Parser vs Parser (`&[u8]` UTF-8 validated, equal `10T` persistent pools)

| Workload | `tanukijson` `1T` | `tanukijson` `10T` Pool | `simdjson` `1T` | `simdjson` `2T` Pipe | `simdjson` `10T` Pool | Notes / Ratio (`1T` / `10T`) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `amazon_cellphones_100x` (`27.77 MB`, `HashMap` merge) | **`5.32 GB/s`** (`tok`) | **`28.50 GB/s`** (`tok`) | `3.82` (`od`) / `3.44` (`dom`) | `5.70` (`od`) | `20.24` (`od`) / `18.08` (`dom`) | **`1.39x`** (`1T`) / **`1.41x`** (`10T`); `lazy` `3.65` (`1T`) / `21.58` (`10T`); `tok_1t_str` **`5.47`** (`brands=10`, `rev=8255100`) |
| `ndjson_400k` full `SUM /latency_us` (`39.15 MB`) | `3.94` (`tok`) / `2.00` (`tape`) / `2.28` (`Venturi T1`) | **`22.95`** (`tok`) / `15.50` (`Venturi T1`) | `4.38` (`od`) / `1.95` (`dom`) | `5.92` (`od`) / `2.19` (`dom`) | `17.75 GB/s` (`od`) | `0.90x` (`1T`) / **`1.29x`** (`10T`) (`sum_all=1999800000`) |
| `ndjson_400k` selective `0.5%` (full parse, `CollectU64`) | `3.52 GB/s` (`tok`) | **`20.42 GB/s`** (`tok`) | `3.89 GB/s` (`od`) | — | `16.45 GB/s` (`od`) | `0.90x` (`1T`) / **`1.24x`** (`10T`) (`err_cnt=2000`, `err_id_sum=399884000`) |
| `ndjson_400k` selective agg (`0.5%` & `>5000`, full parse) | **`4.38 GB/s`** (`tok`) | **`22.65 GB/s`** (`tok`) | `4.06 GB/s` (`od`) | — | `18.01 GB/s` (`od`) | **`1.08x`** (`1T`) / **`1.26x`** (`10T`) (`filt_sum=7567000`) |
| `ndjson_400k` hybrid `status=="ok" && msg.contains("nvme0")` (full JSON parser parity) | `3.28 GB/s` (`hyb_tok_1t_u8`) | **`17.08 GB/s`** (`hyb_tok_mt_u8`) | `3.35 GB/s` (`hyb_1t`) | — | `15.13 GB/s` (`hyb_pool_mt`) | `0.98x` (`1T`) / **`1.13x`** (`10T`) (`hyb_cnt=4000`, `hyb_sum=20088000`) |

### C. Tesla, Venturi Tier 2, Tesla-Venturi Hybrid & `AdaptiveQuery` on `ndjson_400k` (Different Workload Classes)

| Layer / Mode (`Suite 5`) | Query | Throughput | Setup / I/O Cost |
| :--- | :--- | ---: | :--- |
| `N5_TESLA_STREAM` (`JsonMask` strict `1T` / `10T`) | Selective `0.5%` | **`15.61`** / **`71.49 GB/s`** | `0 ms` build (`sel_fast_mt` **`73.19 GB/s`**) |
| `N5_TESLA_STREAM` (`JsonMask` strict `1T` / `10T`) | Selective agg (`0.5%` & `>5000`) | **`15.70`** / **`70.85 GB/s`** | `0 ms` build (`agg_fast_mt` **`70.11 GB/s`**) |
| `N5_TESLA_STREAM` (`NibblePrefilter` `1T`) | Selective `0.5%` | **`40.07 GB/s`** | `0 ms` build (`nib_1t`) |
| `N5_TESLA_PACK` (`.tvj` `Block-64K` / `Clustered-64K`) | Selective `0.5%` (`JsonSig512`) | **`14.72`** / **`176.87 GB/s`** | Build `35.56 ms` (`99.99%` read) / `54.49 ms` (**`0.51%` read**) |
| `N5_VENTURI_T2` (`VenturiStore` `.tvs` stripes) | Selective `0.5%` / Agg | **`2,404.97`** / **`1,814.26 GB/s`** | One-time `ingest_ndjson`: **`10.88 ms`** (**`3.60 GB/s`**) |
| `N5_TESLA_VENTURI` Streaming (`JsonMask` + `LazyOndemand` `1T` / `10T`) | Hybrid (`status=="ok" && nvme0`) | **`28.42`** / **`76.45 GB/s`** | `0 ms` build (`1.75x` `1T` vs baseline) |
| `N5_TESLA_VENTURI` **`VenturiStore` Hybrid** (`DictStr` `/status` + `JsonSig512` `/msg`) | Hybrid (`status=="ok" && nvme0`) | **`1,795.19 GB/s`** | **`0.34%` read** (`RawContains -> DictStr` lowering); `open_lazy`: `25.82 ms` first / `3.78 GB/s` warm |
| `N5_ADAPTIVE` (`AdaptiveQuery` `1T` / `10T`) | Dense (`status=="ok"`) | **`2.13`** / **`11.27 GB/s`** | Auto-selects `EngineRoute::VenturiLaminar` |
| `N5_ADAPTIVE` (`AdaptiveQuery` `1T` / `10T`) | Sparse `0.5%` (`status=="error"`) | **`18.10`** / **`66.60 GB/s`** | Auto-selects `EngineRoute::TeslaDiode` (**`2.22x`** `1T` vs baseline) |
| `N5_ADAPTIVE` (`AdaptiveQuery` `1T` / `10T`) | Hybrid (`status=="ok" && nvme0`) | **`16.59`** / **`62.95 GB/s`** | Auto-selects `EngineRoute::TeslaDiode` (**`2.08x`** `1T` vs baseline) |

## In-Repo Engine Benchmarks (CachyOS, AMD Ryzen 7 255, AVX-512)

> Measured on `CachyOS` (`Linux 7.3.8-1-cachyos x86_64`), `AMD Ryzen 7 255 w/ Radeon 780M Graphics` (10 logical), `rustc 1.100.1 (20ddd0171 2026-11-25)`, `cargo 1.100.1 (3acc79c0c 2026-11-05)`, `RUSTFLAGS="-C target-cpu=native"`, `Timestamp (UTC) 2026-12-19T03:51:59Z`, `release` profile (`lto = "thin"`, `codegen-units = 1`).

### `codec_bench` (`tanukijson::codec` + `derive_json!`, zero external crates, `threads=10`)

| Workload | Latency / Time | Throughput | Notes |
| :--- | ---: | ---: | :--- |
| `[1]` Single `Order<'a>` (`165 B/doc`, `200k` iters) — `from_slice` | **`90.3 ns/doc`** | **`1.83 GB/s`** | Fused Stage-1 UTF-8 + speculative 1-inst key match + zero-copy `&'a str` |
| `[1]` Single `Order<'a>` (`165 B/doc`, `200k` iters) — `to_vec_into` | **`37.2 ns/doc`** | **`4.44 GB/s`** | Compile-time pre-quoted `{"field":` stores + whole-pass AVX-512 |
| `[2]` Typed NDJSON (`200k` rows, `28.62 MiB`) — `for_each_ndjson` (`1T`) | **`12.66 ms`** | **`2.37 GB/s`** | **`15.8 M rows/s`** zero-alloc streaming |
| `[2]` Typed NDJSON (`200k` rows, `28.62 MiB`) — `decode_ndjson` (`1T`) | `15.71 ms` | `1.91 GB/s` | `12.7 M rows/s` into `Vec<Order<'_>>` |
| `[2]` Typed NDJSON (`200k` rows, `28.62 MiB`) — `decode_ndjson_par` (`10T`) | **`4.86 ms`** | **`6.18 GB/s`** | **`41.2 M rows/s`** zero-copy parallel `WorkerPool` |
| `[2]` Typed NDJSON (`200k` rows, `28.62 MiB`) — `encode_ndjson_into` (`1T`) | **`6.51 ms`** | **`4.61 GB/s`** | **`30.7 M rows/s`** single upfront buffer reservation |
| `[2]` Typed NDJSON (`200k` rows, `28.62 MiB`) — `encode_ndjson_par` (`10T`) | **`4.52 ms`** | **`6.64 GB/s`** | **`44.3 M rows/s`** parallel `WorkerPool` |
| `[3]` GeoJSON Ring (`Vec<[f64; 2]>`, `100k` pairs, `2.46 MiB`) — `from_slice` | **`2.04 ms`** | **`1.27 GB/s`** | `ArrayCursor::for_each_f64_pair` |
| `[3]` GeoJSON Ring (`Vec<[f64; 2]>`, `100k` pairs, `2.46 MiB`) — `to_vec_into` | **`2.27 ms`** | **`1.14 GB/s`** | 2-way software-pipelined `write_f64_pair_ptr` |
| `[4]` Numeric Arrays (`Vec<u64>` + `Vec<f64>`, `150k x 2`, `3.29 MiB`) — `from_slice` / `to_vec_into` | `3.15` / **`2.32 ms`** | `1.10` / **`1.49 GB/s`** | Batched raw-pointer numeric loops |

### `json_scan` (`throughput_probe`)

| Workload | Throughput | Iterations |
| :--- | ---: | ---: |
| `32KiB slim_1T` | `14466.4 MB/s` | `138878x`, `blocks 512` |
| `32KiB slim_MT` | `13147.2 MB/s` | `126214x`, `blocks 512` |
| `32KiB tok_MT` | `13701.5 MB/s` | `131535x`, `toks 4118` |
| `4MiB slim_1T` | `13735.0 MB/s` | `1031x`, `blocks 65536` |
| `4MiB slim_MT` | `13759.8 MB/s` | `1032x`, `blocks 65536` |
| `4MiB tok_MT` | `14057.0 MB/s` | `1055x`, `toks 524119` |

### `json_bench` (1T in-repo)

| Stage | `gltf` (`1,120,866 B`) | `safetensors` (`2,435,097 B`) | `tokenizer` (`1,507,611 B`) | `config` (`23,784 B`) |
| :--- | ---: | ---: | ---: | ---: |
| `scan` (stage 1) | `0.04 ms` / `30.11 GB/s` | `0.08 ms` / `29.87 GB/s` | `0.06 ms` / `25.42 GB/s` | `0.00 ms` / `28.62 GB/s` |
| `scan_compact` (reused) | `0.10 ms` / `11.68 GB/s` | `0.20 ms` / `12.28 GB/s` | `0.12 ms` / `12.72 GB/s` | `0.00 ms` / `12.23 GB/s` |
| `scan_compact_light` (reused) | `0.08 ms` / `14.05 GB/s` | `0.16 ms` / `15.06 GB/s` | `0.10 ms` / `15.62 GB/s` | `0.00 ms` / `14.56 GB/s` |
| `scan_bitmasks` (reused) | `0.07 ms` / `16.02 GB/s` | `0.15 ms` / `15.89 GB/s` | `0.10 ms` / `15.79 GB/s` | `0.00 ms` / `15.93 GB/s` |
| `parse (arena)` | `2.63 ms` / `0.43 GB/s` | `3.82 ms` / `0.64 GB/s` | `4.37 ms` / `0.34 GB/s` | `0.04 ms` / `0.54 GB/s` |
| `parse (tape, reused)` | `0.80 ms` / `1.39 GB/s` | `0.92 ms` / `2.63 GB/s` | `0.69 ms` / `2.18 GB/s` | `0.01 ms` / **`3.52 GB/s`** |
| `parse (flat_arena, reused)` | `2.22 ms` / `0.51 GB/s` | `2.91 ms` / `0.84 GB/s` | `2.24 ms` / `0.67 GB/s` | `0.03 ms` / `0.79 GB/s` |
| `to_string (compact)` | `0.98 ms` / `1.14 GB/s` | `0.99 ms` / `2.46 GB/s` | `0.68 ms` / `2.21 GB/s` | `0.01 ms` / **`2.02 GB/s`** |
| `to_string_pretty` | `1.41 ms` / `0.79 GB/s` | `1.50 ms` / `1.63 GB/s` | `0.84 ms` / `1.80 GB/s` | `0.01 ms` / **`1.64 GB/s`** |
| `adapter threed` / `adapter safetensors` | `2.74 ms` / `0.41 GB/s` | `5.19 ms` / `0.47 GB/s` | `4.41 ms` / `0.34 GB/s` | — |
| `ondemand skip (validate)` | `1.23 ms` / `0.91 GB/s` | `1.86 ms` / `1.31 GB/s` | `1.18 ms` / `1.28 GB/s` | `0.01 ms` / `1.60 GB/s` |
| `ondemand threed` / `ondemand safetensors` | `1.46 ms` / `0.77 GB/s` | `2.73 ms` / `0.89 GB/s` | `1.18 ms` / `1.27 GB/s` | — |
| `ondemand lazy+choker` | `0.34 ms` / `3.26 GB/s` | `1.31 ms` / `1.86 GB/s` | `0.13 ms` / `11.61 GB/s` | — |
| `ondemand lazy-bm+choker` | `0.24 ms` / `4.61 GB/s` | `1.15 ms` / `2.11 GB/s` | `0.10 ms` / `14.51 GB/s` | — |
| `ondemand token` | — | `0.59 ms` / `4.16 GB/s` | `0.21 ms` / **`7.21 GB/s`** | — |

Allocations (`alloc` / `peak-live`, MB) remain identical (`0.0 MB` alloc / `0.0 MB` peak-live across all reused `scan_*`, `parse (tape, reused)`, `parse (flat_arena, reused)`, `ondemand lazy*`, and `ondemand token` stages).

### `tesla_bench` (`400,000` docs, `51.21 MB`, `std`)

> `gates: uniform=2000, burst=2000, alt+class=8368; ablations: ngram=false mask=false cluster=false`

| Benchmark | Time | Throughput | Notes |
| :--- | ---: | ---: | :--- |
| `1T NDJSON Tape full parse` | `19.75 ms` | `2.59 GB/s` | Full parse |
| `1T Scan NDJSON Tape parse` | `25.73 ms` | `1.99 GB/s` | Stage 1 + tape |
| `1T Scan NDJSON Lazy (OnDemand)` | `13.05 ms` | `3.92 GB/s` | Lazy |
| `1T NibblePrefilter (line-first)` | **`1.45 ms`** | **`35.43 GB/s`** | `Di = 200.0x`, `hits = 2000` |
| `1T JsonMask (mask-first) + Choker` | `2.78 ms` | `18.39 GB/s` | `hits = 2000` |
| `1T JsonMask + anchored id` | `2.38 ms` | `21.55 GB/s` | `hits = 2000` |
| `1T JsonMask decides (count only)` | `2.60 ms` | `19.70 GB/s` | `hits = 2000` |
| `1T JsonMask alt+class decides` | `5.29 ms` | `9.68 GB/s` | `hits = 8368` |
| `1T PerDoc Pruned (uniform 1/200)` | `2.39 ms` | `21.39 GB/s` | `398000/400000` pruned, `0.26 MB` read, `hits = 2000` |
| `1T PerDoc Pruned (clustered burst)` | `1.50 ms` | `34.25 GB/s` | `398000/400000` pruned, `0.26 MB` read, `hits = 2000` |
| `1T Block-64K Query (uniform)` | `2.60 ms` | `19.70 GB/s` | `1/782` pruned, `51.20 MB` read, `hits = 2000` |
| `1T Clustered-64K Query (uniform)` | `0.09 ms` | `562.01 GB/s` | `780/785` pruned, `0.26 MB` read, `hits = 2000` |
| `1T Clustered-64K OR Query (alt)` | `0.27 ms` | `189.57 GB/s` | `773/785` pruned, `0.68 MB` read, `hits = 5180` |

**Manifest Scaling:** per-doc `38.40 MB` (`400000` docs, decode **`6.93 ms`**, build `78.7 ms`) -> block `75.2 KB` (`782` blocks, decode `0.009 ms`, build `40.7 ms`); clustered block build `115.5 ms` (`785` blocks).

### `venturi_bench` (`std`)

> `ablations: soa=false vault=false zonemap=false esc_gate=false`

- **`[E1]` Uniform `1/200` (`400000` docs, `46.40 MB`, NO clustering):** `Tesla .tvj Block-64K` build `32.03 ms`, query `2.50 ms`, read `46.40 MB` (`100.0%`); `Venturi Tier 2 Stripes` build **`14.48 ms`**, query **`0.01 ms`**, read `0.05 MB` (`0.11%`), `catalog 28.89 KB`; `Venturi ZoneMap MIN/MAX` `0.039 ms`, read `0` bytes.
- **`[E2]` Dense Scan (30%), Full Aggregation (100%) & GROUP BY:** `Tape 1T full parse` `35.28 ms` (`1.32 GB/s`); `Venturi Tier 1 (30% strict)` **`23.60 ms`** (**`1.97 GB/s`**, **`1.49x` vs Tape**); `Venturi Tier 1 (30% early-exit)` **`22.96 ms`** (**`2.02 GB/s`**, **`1.54x` vs Tape**); `Venturi Tier 1 (100% SUM)` **`17.94 ms`** (**`2.59 GB/s`**, **`1.97x` vs Tape**); `Venturi Tier 1 (GROUP BY region)` `26.58 ms` (`1.75 GB/s`, `1.33x` vs Tape).
- **`[E3]` Syntax Immunity (`20000` pretty objs, `\u006fr` + shadow keys):** `1.54 ms` (`exact hits=2000`).
- **`[E4]` Single Giant Document (`36.39 MB`):** `Tape full parse` `13.56 ms` (`2.68 GB/s`) vs `Venturi Subtree Vaulting` **`5.05 ms`** (**`7.21 GB/s`**, **`2.69x` vs Tape**).
- **`[E5]` Lazy Cracking on `400000` docs (`46.40 MB` raw):** crack 2 cols (`/status`, `/id`) `5.66 ms` (`50` blobs), `query_lazy()` **`0.02 ms`**.
- **`[E6]` Hot Tail Append:** append `0.002 ms`, hybrid query (stripes + hot tail) **`0.02 ms`**, `matched=2001` (`hot_tail_rows=2`).

### `graph_bench` (`tanukijson::graph`, default `bpath-simd v0.3.0` vs portable `bpath v0.3.0`)

**`bpath-simd v0.3.0` (default `graph-simd`, `kernel: avx512`):**

- Grid NDJSON (`50176` nodes, `99904` undirected edges, `2.72 MiB`): zero-DOM Venturi -> `CsrGraph` **`4.70 ms`** (**`579.04 MB/s`**), `199808` CSR arcs; `shortest_path (0 -> 50175)` **`1.266 ms/query`** (`cost = 12755`); `shortest_path_bidirectional (0 -> 50175)` `1.411 ms/query`; `Landmarks(16)` build `80.63 ms`, **`ALT` `0.070 ms/query`**, **`Bi-ALT` `0.035 ms/query`** (**`36.2x` faster than Dijkstra**); **`CompactGraph` (`f32` 8 B/arc)** **`1.72 MiB` vs `3.24 MiB` CSR** (`-46.9%` RAM), `sp` `2.967 ms`, `sssp` **`1.093 ms`**; `turns` `12.505 ms` (`cost = 12758`), `time-dependent FIFO` `5.242 ms` (`arr = 16437.7`); `driving_distance (budget=800)` **`0.025 ms/query`** (`983` nodes settled); `k_nearest (k=500)` **`0.010 ms/query`**; `voronoi (64 seeds, full 50k graph)` **`1.491 ms/query`** (`dial2`); `voronoi_into (64 seeds, zero-alloc SoA)` `1.738 ms/query` (`dial2`); `od_cost_matrix_par (64x64 = 4096 pairs, budget=4000)` **`9.01 ms`** (`1536` reachable).
- GeoJSON `FeatureCollection` (`0.43 MiB`, `10000` nodes, `39600` arcs): ingest **`2.54 ms`**, route **`0.185 ms`**, `geo_astar` `0.775 ms` (`21087 m`, `199` hops).
- Tesla Voronoi Auto-Clustering (`40k` docs, `3.63 MiB`, `1/200` rare needle, `59` Voronoi clusters): unclustered build `2.87 ms`, query `0.160 ms`, `hits=200`, pruned `0/58` blocks, read `3.63 MiB`; auto-Voronoi build **`16.90 ms`** (`AVX-512BW` Gray64 + `radix_sort_u64_u32` + 4-slot `AVX-512 VPOPCNTDQ` ring), query **`0.056 ms`** (**`2.86x`** vs unclustered), `hits=200`, pruned **`54/77`** blocks, read **`1.40 MiB`** (`-61.4%` I/O).
- Distilled `bpath-rs v0.5.0` Wave 1 upgrades (interleaved bare-metal A/B on `CachyOS` Zen 4): `SelectionMask::count_ones` (`csa64_popcnt_words` `AVX-512 VPOPCNTDQ`) **`5.66x`** (`1T`); `Landmarks(16)` build **`4.85x`** (`125.25 ms` -> **`25.80 ms`** MT, **`2.09x`** 1T, **`6.13 MiB`** `-50%` symmetric RAM) with `ALT` **`0.026 ms/query`** & `Bi-ALT` **`0.033 ms/query`**; `VenturiStore DictStr -> CsrGraph` **`2.88x`** (`3.45 ms` -> **`1.20 ms`**); `VenturiStore::top_k_u64` (`200k` rows, `k=25`) **`2.54x`** (`0.744 ms` -> **`0.293 ms`**); `Named String NDJSON -> CsrGraph` **`2.37x`** (`10.27 ms` -> **`4.33 ms`**); `VenturiStore RawStr -> CsrGraph` **`1.52x`** (`5.02 ms` -> **`3.31 ms`**); `GeoJSON HaversineInt -> CsrGraph` **`1.39x`** (`3.15 ms` -> **`2.26 ms`**); plus `fps_waypoints(16)` (`14.67–16.19 ms`), deterministic parallel `brandes_betweenness` (`64` seeds, `R=3000`: `24.37–29.16 ms`), `tesla_valve_graph + diodicity` (`6.84–10.81 ms`, `3.46x` ratio), and `venturi_throat_join` (`22.81–25.97 ms`).
- Distilled `bpath-rs` Wave 2 upgrades (bare-metal `CachyOS` `Linux 7.4.0-6-cachyos`, Zen 4 `AVX-512`):
  - **Venturi `CSA64` Quorum Sieve (`SelectionMask::quorum_at_least`, `262,144` rows × `16` predicates, `>= 10`):** **`0.040–0.042 ms` vs `2.306–2.352 ms` scalar (`54.8–58.7x` speedup)** (`hits=60,252`), plus zero-false-negative Tesla `.tvj` `PackStore::{block_query_quorum, block_query_fuzzy}` block pruning (`AVX-512 VPOPCNTDQ` `_mm512_andnot_si512` `sig512_missing_bits_words`).
  - **Dynamic $O(1)$ Street Closure + `Bi-ALT` (`close_undirected_edge` / `set_undirected_edge_weight`):** **`0.030–0.048 ms/step` (`0 ns` CSR & `Landmarks` rebuild, `cost=12755`)** vs `25.22–53.89 ms` full CSR + `Landmarks(16)` rebuild (**`841–1,112x` speedup**), with 64-lane incremental `set_undirected_edge_weight_with_landmarks` repair on weight decreases.
  - **Zero-Alloc `WorkerPool` Batch SSSP, $k$-NN CSR, `SignedJsonGraph` & Theorem-52 Hub-Rendezvous:** `solve_batch_into` (`16 × 50,176` vertices) **`2.79–3.16 ms`** (`f64`) / **`2.90–3.10 ms`** (`CompactGraph f32`); `knn_csr` (`128 × 16`, `nnz=2,048`) **`0.30–0.34 ms`**; `SignedJsonGraph` (`5,000` vertices with negative-weight arcs, SLF SPFA potentials + Johnson reweighting) **`0.37–1.15 ms` build** & **`0.203–0.225 ms` exact signed shortest path** (`cost=614.0`); L1-streamed parallel `od_cost_matrix_rendezvous_into` (`64×64`, `R=4000`, `1,536` reachable pairs, `12.16–13.82 ms` vs `9.33–13.11 ms` unilateral on 2D grid — designed for sparse COO `od_rendezvous_sparse` on asymmetric / high-branching JSON graphs without materializing `|S| × |T|`).
  - **Constrained & Combinatorial Solvers:** scale-calibrated `tesla_valve_calibrated_graph` + automatic radial `route_tesla_escape`, 1-pass dual-attribute NDJSON `from_ndjson_dual_edges*` + adaptive Bi-MitM `shortest_path_rcspp` & callback-driven lazy `implicit_bidir_rcspp`, sublinear 64-ary `HorizonVPAWS` capacitated/edge-disjoint multi-flow routing (`route_capacitated_flows_vpaws`, `route_disjoint_paths_vpaws`), and algebraic `MicroCDCL` (`3-XOR` Gaussian elimination + `AND`-gate congruence + `1-UIP` + cardinality totalizers).
- Distilled `bpath-qft` & Fredkin Wave 3 upgrades (bare-metal `CachyOS` `Linux 7.4.0-6-cachyos`, Zen 4 `AVX-512`):
  - **Fredkin `BitmaskPredicateTape` (`SelectionMask::eval_predicate_tape`, `262,144` rows, `8` vars, `6` hash-consed ops):** **`0.039–0.044 ms`** (**`6.72G rows/s`**, `hits=138,756`), plus `#![no_std]` 3-valued Kleene dual-rail `(may_true, may_false)` `StripeCatalog::eval_zone_map_kleene_tape` and `PackStore::{query_predicate_tape, block_query_predicate_tape}` (**`0` false negatives** under arbitrary `NOT`/`XOR`/`ITE`) and `< 200 ns` `PROVEN UNSAT` / CEC short-circuiting (`is_unsatisfiable`, `is_unsat_with_constraints`, `is_equivalent`).
  - **Bonsai-2 Dual-Envelope `WH-D` `Soft-L1 CSA64` Vector Search (`WhSoftL1Index`, `16,384 × 16-D` with `60x` outlier channel):** span crest ratio reduced **`12.9` -> `1.0`**, pruning **`99.68%`** of vectors (`exact_evals=53/16,384`, `hits=34`, **`0` false negatives**) in **`0.051–0.057 ms` vs `0.164–0.166 ms` brute-force (`2.9–3.2x` speedup, `build=4.37–7.08 ms`)**.
  - **`Occ3Tree` XOR-Leaf 2-Core Peeling (`JsonGraph::peel_leaf_trees`, `50,176` nodes):** **`4.24–4.76 ms`** single-pass $O(|V| + |E|)$ degree-1 tree peeling backed by `#![no_std]` `33.3 KiB` L1 `Occ3Tree`.
  - **Capacity-Balanced `3-Switch` Optimal-Transport Graph Partitioning (`JsonGraph::balanced_partition`, `8` shards on `50,176` nodes):** **`101.88–109.03 ms`** (`solve_batch` + `kantorovich_gs_potentials` + `250` Critical-Horizon `2-switch`es + `6` Kempe `3-switch`es), alongside `wasserstein1_ot` and `multi_portal_laguerre`.
  - **Multi-Waypoint Geodesic `pseudotime` (`16` FPS waypoints, `CompactGraph f32`, `50,176` nodes, `20` iterations):** **`30.21–35.25 ms`** across `WorkerPool`, alongside canonical `graph6` (`to_graph6`, `from_graph6`) and bit-parallel `POPCNT` motif auditing (`audit_motifs_bitparallel`).
  - **GeoJSON `SV-GJK++` with `48 B` `SimplexCache48` `DSS` (`JsonGraph::nodes_within_convex_polygon_gjk`, `10,000` GeoJSON nodes):** **`0.142–0.160 ms`** (**`14.2 ns/node`**, `hits=100`, **`9,898 / 9,900` (`99.98%`) exterior vertices certified in `O(1)` 1-probe `DSS` early exits**), backed by `#![no_std]` zero-heap Shewchuk/Dekker `StackExpansion`.

**`bpath v0.3.0` (`--no-default-features --features graph`, portable, `kernel: portable`):**

- Grid NDJSON: zero-DOM Venturi -> `CsrGraph` `5.63 ms` (`483.14 MB/s`), `199808` CSR arcs; `shortest_path (0 -> 50175)` `1.336 ms/query` (`cost = 12755`); `shortest_path_bidirectional` `1.367 ms/query`; `Landmarks(16)` build `73.06 ms`, `ALT` `0.069 ms/query`, **`Bi-ALT` `0.036 ms/query`**; `CompactGraph` (`1.72 MiB` vs `3.24 MiB` CSR) `sp` `2.477 ms`, `sssp` `1.092 ms`; `turns` `12.903 ms`, `time-dependent FIFO` `5.060 ms`; `driving_distance (budget=800)` `0.027 ms/query`; `k_nearest (k=500)` `0.012 ms/query`; `voronoi (64 seeds)` `1.566 ms/query`; `voronoi_into (64 seeds, zero-alloc SoA)` **`1.220 ms/query`**; `od_cost_matrix_par` `9.00 ms` (`1536` reachable).
- GeoJSON `FeatureCollection` (`0.43 MiB`, `10000` nodes, `39600` arcs): ingest `3.19 ms`, route `0.302 ms`, `geo_astar` `1.395 ms` (`21087 m`, `199` hops).
- Tesla Voronoi Auto-Clustering: unclustered build `3.75 ms`, query `0.350 ms`; auto-Voronoi build `25.74 ms`, query **`0.086 ms`** (**`4.07x`** vs unclustered), `hits=200`, pruned `54/77` blocks, read `1.40 MiB` (`-61.4%` I/O).
- Wave 2 portable (`kernel: portable`): Venturi `CSA64` quorum (`262k × 16`, `>= 10`) **`0.038 ms` vs `2.413 ms` scalar (`63.0x`)**; Dynamic $O(1)$ closure + `Bi-ALT` **`0.046–0.073 ms/step`** vs `23.29–59.03 ms` full rebuild (**`507–956x`**); `solve_batch` (`16×50k`) **`3.35 ms`** (`f64`) / **`2.82 ms`** (`Compact f32`); `knn_csr` (`128×16`) **`0.27 ms`**; `SignedJsonGraph` (`5k`) **`0.44 ms` build**, **`0.250 ms` route**.
- Wave 3 portable (`kernel: portable`): Fredkin `BitmaskPredicateTape` (`262k` rows, `8` vars, `6` ops) **`0.039 ms`** (`hits=138,756`); Bonsai-2 `WH-D` `Soft-L1 CSA64` (`16k × 16-D`, `60x` outlier, crest `12.9 -> 1.0`) **`0.060 ms` vs `0.167 ms` brute-force (`2.8x`, `exact_evals=53/16,384`, `build=6.87 ms`)**; `Occ3` XOR-leaf 2-core peel (`50k`) **`4.93 ms`**; Balanced `3-Switch` OT (`8` shards, `50k`) **`104.85 ms`** (`250` `2-switch`, `6` `3-switch`); `pseudotime` (`16` wp `Compact f32`, `50k`, `20` iters) **`43.38 ms`**; GeoJSON `SV-GJK++` `48 B` `DSS` (`10k` nodes) **`0.285 ms`** (`hits=100`, `9,898` 1-probe `DSS` exits).

## Reproduce vs simdjson on Your Machine

Both harnesses (`scripts/simdjson-bench/simdjson_ref.cpp` and `scripts/simdjson-bench/tanuki_ref/src/main.rs`) auto-fetch upstream `simdjson` single-header sources and the 15 `simdjson-data` corpora into `target/simdjson-bench-deps`, verify identical result checksums/counts across every benchmark, and log full system details:

```bash
# Linux / macOS (writes target/bench_vs_simdjson_unix.txt)
./scripts/bench-vs-simdjson.sh           # optional: --compiler clang|gcc --threads N
```

In-repo engine benchmarks:

```bash
cargo run --release --example codec_bench
cargo run --release --example json_bench
cargo run --release --example tesla_bench     # TANUKIJSON_ABLATE_{NGRAM,MASK,CLUSTER}=1
cargo run --release --example venturi_bench
cargo run --release --example graph_bench     # default graph-simd (bpath-simd v0.3.0)
cargo run --release --example graph_bench --no-default-features --features graph
```

**Harness fairness & methodology design:**

- **CPU backend naming:** `"icelake"` in `simdjson` output is `simdjson`'s internal name for its AVX-512BW/VBMI2/VPCLMULQDQ implementation, which it selects at runtime on AMD Zen 4 and Zen 5 CPUs as well as Intel Ice Lake+.
- **Cross-TU inlining parity:** `simdjson_ref` builds in single-TU unity mode (`-DBENCH_INCLUDE_SIMDJSON_CPP`, `-O3 -march=native`) to match Rust's `lto = "thin", codegen-units = 1`.
- **UTF-8 validation (`&[u8]` vs `&str`):** `tanuki_ref` measures UTF-8-validated `&[u8]` entry points (`parse_tape_bytes_into`, `minify_bytes_checked_into`, `TokenOndemand::from_bytes`, `LazyOndemand::from_bytes`) as primary apples-to-apples columns alongside pre-validated `&str` columns (`*_str`), and separates full Stage-1 token indexing (`s1_tok_u8`) from bitmask-only scanning (`s1_slim`). The Keiser-Lemire `AVX-512BW` / `AVX2` / `NEON` / `WASM simd128` / 64-bit SWAR UTF-8 state machine is fused directly into Stage 1 (`json_scan`), so `&[u8]` entry points validate UTF-8 in the same pass as structural tokenization.
- **Equal-thread pools:** Both binaries accept `--threads N` and benchmark persistent pre-warmed worker pools with pre-allocated per-worker parser state (`od_pool_mt` vs `tok_pool_mt_u8`) in addition to 1T baselines and `simdjson`'s built-in 2-thread `iterate_many` pipeline (`2t_pipe`).
- **Separated workload classes:** Suite 5 separates (A) full raw-JSON parsing of every line (`N5_PARSER`), (B) Tesla streaming byte-pattern prefiltering (`N5_TESLA_STREAM`) and indexed `.tvj` packs (`N5_TESLA_PACK`, reporting `build_ms` and `read_pct` explicitly), (C) Venturi Tier 2 pre-ingested columnar queries (`N5_VENTURI_T2`, reporting one-time `ingest_ms` explicitly), (D) Tesla-Venturi hybrid queries (`N5_TESLA_VENTURI`, comparing full-JSON parser parity `hyb_tok` vs `simdjson` `N5_HYBRID` separately from Tesla streaming `hyb_tesla`, `VenturiStore` columnar hybrid `hyb_tv_store`, and lazy cracking `open_lazy`), and (E) `AdaptiveQuery` (`N5_ADAPTIVE`: Rule 0 `AutoFormat` JSONC fallback -> `StreamVault` -> 64-line L1 pilot -> `TeslaDiode` vs `VenturiLaminar`).

## Environment & Reproducibility

- **OS / CPU:** `CachyOS` (`Linux 7.3.8-1-cachyos x86_64`), `AMD Ryzen 7 255 w/ Radeon 780M Graphics` (`5` cores / `10` logical CPUs, runtime-dispatched x86_64 AVX-512BW/VBMI2/VPCLMULQDQ, `tmpfs` `/tmp`)
- **Toolchain:** `rustc 1.100.1 (20ddd0171 2026-11-25)`, `cargo 1.100.1 (3acc79c0c 2026-11-05)`, `release` profile (`lto = "thin"`, `codegen-units = 1`), `RUSTFLAGS="-C target-cpu=native"`
- **Source Footprint (`src/**/*.rs`):** `52` files, `81525` LOC
- **Commands:**
  ```bash
  ./scripts/bench-vs-simdjson.sh
  cargo run --release --example codec_bench
  cargo run --release --example json_bench
  cargo run --release --example tesla_bench   # TANUKIJSON_ABLATE_{NGRAM,MASK,CLUSTER}=1
  cargo run --release --example venturi_bench
  cargo run --release --example graph_bench
  cargo run --release --example graph_bench --no-default-features --features graph
  ```
