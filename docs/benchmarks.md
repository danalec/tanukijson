# Benchmarks & Comparative Suite

## Latest Local Release Benchmarks (AMD Ryzen 9 7950X3D, Windows 11 Pro N, AVX-512, `std`, Zero External Dependencies)

> Measured natively on Microsoft Windows 11 Pro N (`10.0.26300`), AMD Ryzen 9 7950X3D (16 cores / 32 logical), `rustc 1.100.1`, commit `3215dd9` (`2026-12-14T14:48:48Z`), `RUSTFLAGS="-C target-cpu=native"`, via `.\scripts\bench-windows.ps1`:

```powershell
$env:RUSTFLAGS = "-C target-cpu=native"
.\scripts\bench-windows.ps1
```

- **`json_scan` (`throughput_probe`):** `32KiB slim_1T 18347.3 MB/s`, `32KiB slim_MT 18238.2 MB/s`, `32KiB tok_MT 16787.6 MB/s`, `4MiB slim_1T 10025.3 MB/s`, `4MiB slim_MT 9946.5 MB/s`, `4MiB tok_MT 14661.7 MB/s`.
- **`json_bench` (1T in-repo):**
  - `gltf` (`1,120,866 B`): `scan 17.68 GB/s` (`0.06 ms`), `scan_compact 13.89 GB/s`, `scan_compact_light 15.63 GB/s` (`0.07 ms`), `scan_bitmasks 19.16 GB/s` (`0.06 ms`), `arena 0.33 GB/s`, `tape 1.59 GB/s` (`0.70 ms`), `flat_arena 0.58 GB/s`, `to_string 1.06 GB/s`, `to_string_pretty 0.72 GB/s`, `ondemand skip 0.72 GB/s`, `ondemand lazy+choker 3.85 GB/s` (`0.29 ms`), `ondemand lazy-bm+choker 5.23 GB/s` (`0.21 ms`).
  - `safetensors` (`2,435,097 B`): `scan 14.12 GB/s` (`0.17 ms`), `scan_compact 14.25 GB/s`, `scan_compact_light 16.98 GB/s` (`0.14 ms`), `scan_bitmasks 19.04 GB/s` (`0.13 ms`), `arena 0.45 GB/s`, `tape 2.87 GB/s` (`0.85 ms`), `flat_arena 0.94 GB/s`, `to_string 1.90 GB/s` (`1.28 ms`), `to_string_pretty 1.37 GB/s`, `lazy+choker 2.55 GB/s` (`0.95 ms`), `lazy-bm+choker 2.41 GB/s` (`1.01 ms`), `ondemand token 5.07 GB/s` (`0.48 ms`, `1.77x vs Tape`).
  - `tokenizer` (`1,507,611 B`): `scan 12.22 GB/s` (`0.12 ms`), `scan_compact 14.93 GB/s`, `scan_compact_light 17.93 GB/s` (`0.08 ms`), `scan_bitmasks 18.96 GB/s` (`0.08 ms`), `arena 0.23 GB/s`, `tape 2.44 GB/s` (`0.62 ms`), `flat_arena 0.82 GB/s`, `to_string 1.44 GB/s`, `lazy+choker 13.97 GB/s` (`0.11 ms`), `lazy-bm+choker 17.80 GB/s` (`0.08 ms`), `ondemand token 8.41 GB/s` (`0.18 ms`).
  - `config` (`23,784 B`): `scan 23.78 GB/s`, `scan_compact_light 13.99 GB/s`, `scan_bitmasks 18.30 GB/s`, `tape 4.17 GB/s` (`0.01 ms`), `flat_arena 0.90 GB/s`, `to_string 2.02 GB/s` (`0.01 ms`).
- **`tesla_bench` (`400,000` docs, `51.21 MB`, `std`):**
  - `1T NDJSON Tape`: `16.22 ms` (`3.16 GB/s`); `1T Scan NDJSON Tape`: `22.39 ms` (`2.29 GB/s`); `1T Scan NDJSON Lazy`: `12.12 ms` (`4.23 GB/s`).
  - `1T NibblePrefilter`: `2.07 ms` (`24.73 GB/s`); `1T JsonMask + Choker`: `2.61 ms` (`19.62 GB/s`); `1T JsonMask + anchored id`: `2.42 ms` (`21.12 GB/s`); `1T JsonMask decides`: `2.30 ms` (`22.26 GB/s`); `1T JsonMask alt+class decides`: `5.57 ms` (`9.20 GB/s`, `8368` hits).
  - Manifest builds: per-doc `38.40 MB` (`4.83 ms` decode, `48.1 ms` build); block `.tvj` `75.2 KB` (`782` blocks, `0.028 ms` decode, `21.6 ms` build); clustered block `.tvj` `79.6 ms` (`785` blocks).
  - `1T PerDoc Pruned (uniform 1/200)`: `2.01 ms` (`25.53 GB/s`, `398000/400000` pruned); `1T PerDoc Pruned (burst)`: `1.82 ms` (`28.12 GB/s`); `1T Block-64K Query`: `2.61 ms` (`19.60 GB/s`); `1T Clustered-64K Query`: `0.09 ms` (`602.42 GB/s`, `780/785` pruned, `0.26 MB` read); `1T Clustered-64K OR Query`: `0.24 ms` (`215.78 GB/s`, `773/785` pruned, `0.68 MB` read).
- **`venturi_bench` (`400,000` docs, `46.40 MB`, `std`):**
  - `[E1]` Uniform `1/200`: `Tesla .tvj Block-64K` build `20.25 ms`, query `2.69 ms` (`100.0%` read); `Venturi Tier 2` build `12.17 ms`, query **`0.02 ms`**, `0.05 MB` (`0.11%`) read (`catalog 28.89 KB`); `ZoneMap MIN/MAX` `0.061 ms`, `0` bytes read.
  - `[E2]` Dense/Aggr: `1T Tape` `30.07 ms` (`1.54 GB/s`) vs `Venturi Tier 1 (30% strict)` `25.54 ms` (`1.82 GB/s`, `1.18x`), `(30% early-exit)` `24.20 ms` (`1.92 GB/s`, `1.24x`), `100% SUM` `23.01 ms` (`2.02 GB/s`, `1.31x`), `GROUP BY region` `27.34 ms` (`1.70 GB/s`, `1.10x`).
  - `[E3]` Syntax immunity (`20,000` pretty + `\u006fr` + shadow keys): `1.41 ms` (`2000` exact hits).
  - `[E4]` Single Giant Document (`36.39 MB`): `Tape` `17.67 ms` (`2.06 GB/s`) vs `Venturi Subtree Vaulting` **`2.82 ms`** (**`12.90 GB/s`**, **`6.26x vs Tape`**).
  - `[E5]` Lazy Cracking: crack 2 cols `4.66 ms` (`50` blobs), `query_lazy()` **`0.02 ms`**.
  - `[E6]` Hot Tail Append: append `0.002 ms`, hybrid query **`0.02 ms`** (`matched=2001`, `hot_tail_rows=2`).

## Head-to-Head vs Upstream `simdjson` (Windows 11, AMD Ryzen 9 7950X3D, `icelake`)

> Measured natively on Microsoft Windows 11 Pro N (`10.0.26300`), AMD Ryzen 9 7950X3D (16 cores / 32 logical, AVX-512), `rustc 1.100.1` (`RUSTFLAGS="-C target-cpu=native"`, commit `3215dd9`, `2026-12-14T14:46:54Z`) vs upstream `simdjson` (`commit 0fd234a`, `SIMDJSON_IMPL=icelake`, `clang++ 23.1.7 -O3 -DNDEBUG -std=c++20 -march=native -DSIMDJSON_THREADS_ENABLED=1`), collected via `.\scripts\bench-vs-simdjson-windows.ps1`.

| Workload | `tanukijson` | `simdjson` (`icelake`) | Speedup / Notes |
| :--- | ---: | ---: | :--- |
| Stage 1 Structural Scan (14-corpus geomean) | **`20.29 GB/s`** (`s1_slim`) | `18.40 GB/s` | **`1.10x`** (wins `11/14`; `s1_tok` `18.69 GB/s`, `1.02x`) |
| Full DOM Parse (14-corpus geomean) | **`3.57 GB/s`** (`Tape`) | `3.54 GB/s` (padded) | **`1.01x`** padded / **`1.22x`** vs unpadded `2.93` (wins `8/14` padded & `11/14` unpadded, incl. `canada` `1.70` vs `1.67`/`1.19`, `github_events` `6.81` vs `5.94`, `twitter` `6.09` vs `5.50`, `twitterescaped` `4.34` vs `3.50`/`2.20`; `FlatArena` `1.44 GB/s`) |
| SIMD Minify (14-corpus geomean) | **`40.08 GB/s`** | `38.54 GB/s` | **`1.04x`** (wins `8/14`; peaks `52.36` `numbers`, `51.11` `canada`, `45.19` `mesh.pretty`, `44.38` `mesh`) |
| Compact Serialize DOM (14-corpus geomean) | **`3.76 GB/s`** (`Tape`) | `2.21 GB/s` (`string_builder`) | **`1.70x`** (wins **`14/14`**; peaks `12.22` `gsoc-2018`, `7.20` `github_events`, `6.71` `twitter`) |
| `distinct_user_id` (`twitter.json`, 115 IDs) | `10.13 GB/s` (`TokenOndemand`) / `4.52` (`Tape`) | **`11.12 GB/s`** (`od`) / `4.85` (`dom`) | **`1.16x`** vs `od_ptr` (`8.70`); `Lazy+Choker` `8.19` |
| `top_tweet` (`twitter.json`) | **`11.05 GB/s`** (`TokenOndemand`) / **`5.25`** (`Tape`) | `10.65 GB/s` (`od`) / `5.08` (`dom`) | **`1.04x`** vs `od`, **`1.03x`** (`Tape` vs `dom`); `Lazy+Choker` `8.80` |
| `find_tweet` (`twitter.json`) | **`16.32 GB/s`** (`Lazy+Choker`) / **`5.65`** (`Tape`) | `15.95 GB/s` (`od`) / `5.26` (`dom`) | **`1.02x`** vs `od`, **`1.07x`** (`Tape` vs `dom`); `TokenOndemand` `15.81` |
| `partial_tweets` (`twitter.json`, 100 docs) | `9.79 GB/s` (`TokenOndemand`) / `3.96` (`Tape`) | **`10.34 GB/s`** (`od`) / `4.99` (`dom`) | `0.95x` vs `od`; `Lazy+Choker` `6.38` |
| JSON Pointer (`twitter` / `citm`) | **`16.05`** (`Lazy`) / **`19.36 GB/s`** (`Lazy`) | `10.94` / `18.65 GB/s` | **`1.47x`** / **`1.04x`** (`tw_tok` `10.59`, `citm_tok` `18.49`) |
| `canada_coords` (`canada.json`, `55,563` pts) | **`2.10 GB/s`** (`TokenOndemand`) / `1.41` (`Tape`) | `1.83 GB/s` (`od`) / `1.60` (`dom`) | **`1.15x`** vs `od`; `Lazy` `1.74` |
| `amazon_cellphones_100x` (`27.77 MB` NDJSON) | **`5.14`** (`1T tok`) / **`8.66`** (`tape_par`) | `4.61` (`1T od`) / `5.16` (`od_threaded`) | **`1.11x`** (`1T`) / **`1.68x`** (`MT`; `lazy_par` `8.09`) |
| `ndjson_400k` full `SUM` (`39.15 MB`) | `4.01` (`1T tok`) / **`32.23`** (`Venturi T1 MT`) | **`5.03`** (`1T od`) / `5.45` (`od_thr`) | **`5.91x`** (`MT`; `venturi_1t` `2.85`, `tape_1t` `2.41` vs `dom_1t` `2.24`) |
| `ndjson_400k` selective `0.5%` | **`12.31`** (`1T strict`) / **`96.66`** (`MT strict`) / **`101.84`** (`MT fast`) | `4.30` (`1T`) / `15.24` (`MT`) | **`2.86x`** (`1T`) / **`6.68x`** (`MT`); `agg_1t` `11.20`/**`16.67`** (`MT` **`100.05`**/`101.47`) vs `4.59`; Tier 2 **`2,476.15`** (`sel`, **`162x`** vs `sel_16t`) / **`1,916.35`** (`agg`, **`71x` faster than `0.3.1`**) |

## Head-to-Head vs Upstream `simdjson` (CachyOS, AMD Ryzen 7 255, `icelake`)

> Measured sequentially on `CachyOS` (`Linux 7.3.8-1-cachyos x86_64`, `AMD Ryzen 7 255`, 5 cores / 10 threads, runtime-dispatched AVX-512, `tmpfs`) against upstream `simdjson` (`commit 0fd234a`, `SIMDJSON_IMPL=icelake`, `g++ 16.2.1 -O3 -DNDEBUG -std=c++20 -pthread`).

| Workload | `tanukijson` | `simdjson` (`icelake`) | Speedup / Notes |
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
