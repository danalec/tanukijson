<p align="center">
  <img src="assets/icon.png" width="128" alt="tanukijson" />
</p>

<h1 align="center"><a href="https://youtu.be/2DVE9H8IwR4">tanukijson</a></h1>

<p align="center">
  Zero-third-party-dependency <code>std</code> and <code>#![no_std] + alloc</code> Rust — runtime-dispatched multi-core SIMD JSON, columnar &amp; graph engine
</p>

<p align="center">
  <a href="https://github.com/danalec/tanukijson/actions/workflows/ci.yml"><img src="https://github.com/danalec/tanukijson/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="https://crates.io/crates/tanukijson"><img src="https://img.shields.io/crates/v/tanukijson.svg" alt="crates.io" /></a>
  <a href="https://docs.rs/tanukijson"><img src="https://docs.rs/tanukijson/badge.svg" alt="docs.rs" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-AGPL--3.0%20%2B%20Commercial-blue.svg" alt="License: AGPL-3.0 + Commercial" /></a>
</p>

Fast, self-contained JSON engine written in 100% zero-third-party-dependency Rust across **every** feature combination (`--no-default-features`, `default`, and `--all-features`). Default features (`std`, `dom`, `query`, `tesla`, `venturi`, `graph-simd`) ship only first-party crates (`tanukijson` + `bpath-simd v0.3.0`, AGPL-3.0 + Commercial) with zero external dependencies, while `default-features = false` builds a 0-crate `#![no_std] + alloc` core (including the native typed `codec` + `derive_json!`) for bare-metal and WASM targets. At runtime it automatically dispatches the fastest SIMD kernels available on your hardware (AVX-512, AVX2, SSE4.2, NEON, WASM `simd128`, or portable SWAR) and scales across cores with a built-in `WorkerPool`.

## Highlights

- **Fused Keiser-Lemire SIMD UTF-8 Validation:** Runtime-dispatched `AVX-512BW` / `AVX2` / `NEON` / 64-bit SWAR Keiser-Lemire state machines fused directly into Stage 1 (`json_scan`), so `&[u8]` entry points validate UTF-8 in the same pass as structural tokenization (`minify_bytes_checked`, `parse_tape_bytes_into`, `parse_flat_bytes_into`, `TokenOndemand::from_bytes`, `LazyOndemand::from_bytes`, `codec::from_slice`, `codec::for_each_ndjson`, `for_each_ndjson_tape_batch_bytes`, `for_each_ndjson_lazy_batch_bytes`, `for_each_ndjson_token_batch_bytes`, `project_ndjson_bytes`, `project_ndjson_par_bytes`, `project_ndjson_with_config_bytes`, and standalone `validate_utf8`).
- **`#![no_std] + alloc` Core & 100% Zero Third-Party Crates:** Every feature combination (`--no-default-features`, `default`, `--all-features`) compiles zero third-party crates (enforced in CI over `Cargo.toml` and `Cargo.lock`). `default-features = false` builds a 0-crate bare-metal `no_std + alloc` core (`x86_64-unknown-none`, `aarch64-unknown-none`, `wasm32-unknown-unknown`) including `tape`, `ondemand`, `minify`, `writer`, `jsonc`, `codec`, `#![no_std]` Fredkin `BitmaskPredicateTape` (`IteDag` + 3-valued Kleene dual-rail pruning + `PROVEN UNSAT` / CEC), `Occ3Tree` (`33.3 KiB` L1 3-level 64-ary occupancy tree for `262,144` slots + `EpochSparseMap`), and `#![no_std]` Shewchuk/Dekker `StackExpansion` + `SV-GJK++` (`48 B` `SimplexCache48` `DSS`) exact spatial certifiers (`geo_exact`), with optional `dom` and `query` layers; `--no-default-features --features graph` selects portable AVX2-free `bpath v0.3.0`.
- **Built-In Ultra-Fast Typed Codec (`tanukijson::codec` + `derive_json!`, zero proc-macros):** Always available in both `no_std + alloc` and `std` without `serde` or `syn`/`quote`/`proc-macro2`. `derive_json!` compiles in-order `"field":` headers to speculative 1-instruction immediate word compares over `TokenOndemand` (falling back seamlessly to out-of-order scanning + 4-way MLP subtree skipping) and fuses `{"field":` / `,"field":` headers at compile time into direct raw-pointer stores (`37.2 ns/doc` / `4.44 GB/s` single-struct encode, `90.3 ns/doc` / `1.83 GB/s` zero-copy decode, `6.18 GB/s` / `41.2M rows/s` `decode_ndjson_par`, `6.64 GB/s` / `44.3M rows/s` `encode_ndjson_par`).
- **Tape & DOM Parsing:** Pick between a zero-copy 8B/word borrowed `Tape`, a reusable SOA `FlatArena`, or a classic interned `Arena` (via both `&str` and single-pass UTF-8-validated `&[u8]` entry points like `parse_tape_bytes_into` and `parse_flat_bytes_into`).
- **Lazy On-Demand Navigation:** Skip untouched objects and arrays cleanly at bitmask/token speed with `TokenOndemand`, `LazyOndemand`, `Ondemand`, and `KeyChoker`.
- **Standard Queries:** Navigate any representation with RFC 6901 JSON Pointer and RFC 9535 JSONPath, including zero-DOM streaming JSONPath evaluated directly over Stage-1 `TokenOndemand` (`CompiledJsonPath::query_ondemand_raw`, `query_ondemand_bytes_raw`, `for_each_ondemand`) with the full selector set (negative indices and slices, unions, recursive descent) and no `Tape` or `Arena` built.
- **Fast Output:** Serialize borrowed strings without re-scanning (`to_string`, `TapeValue::to_json_string`), format float pairs through 2-way software-pipelined `write_f64_pair_ptr`, strip whitespace with `minify`, and emit zero-DOM streaming output through `JsonWriter` (compact and pretty, with NDJSON `finish_line()`) or `JsonIoWriter` (a 64 KiB auto-flushing `std::io::Write` sink).
- **SIMD JSONC, Rule 0 `AutoFormat` Routing & RFC 7396 JSON Merge Patch (`jsonc`):** Runtime-dispatched **AVX-512BW (64 B/iter `vpshufb` + in-register draining)** / AVX2 / scalar offset-preserving BOM, comment, and trailing-comma stripping (`strip_jsonc`, `strip_jsonc_in_place`, `parse_tape_jsonc_in_place`, `parse_jsonc`), branchless `prefix_xor` SIMD `is_jsonc_candidate`, zero-overhead Rule 0 `AutoFormat` JSON/JSONC auto-routing (`parse_tape_auto_in_place`, `parse_flat_auto`, `parse_flat_auto_bytes_into`, `parse_auto`, `parse_auto_bytes`), surgical comment-preserving edits (`set_jsonc_field`, `remove_jsonc_field`), and RFC 7396 JSON Merge Patch (`merge_patch_json`, `merge_patch_jsonc_preserving`, `merge_patch_arena`).
- **Tesla Valve NDJSON Prefiltering:** Filter selective NDJSON streams and indexed `.tvj` packs before parsing with zero false negatives (`tesla`), including a shared 2-load adjacent-bigram AVX-512BW/AVX2 kernel for 2–3 literal arms (`SharedBigram23`), single-pass fused guard-byte document rejection (`probe_doc_reject` / `can_reject_document_before_strip`), 64-lane vertical Carry-Save Adder (`CSA64`) $K$-of-$M$ quorum & `AVX-512 VPOPCNTDQ` fuzzy `JsonSig512` pack pruning (`PackStore::{query_quorum, block_query_quorum, query_fuzzy, block_query_fuzzy}`), 3-valued Kleene dual-rail arbitrary boolean (`NOT`/`XOR`/`ITE`) `BitmaskPredicateTape` block & per-doc pruning (`PackStore::{query_predicate_tape, block_query_predicate_tape}` with `0` false negatives and `PROVEN UNSAT` short-circuiting), and canonical-order `pos == 0` → `pos > 0` parallel line-numbered scanning (`for_each_matching_line_with_options`, `par_for_each_matching_line_with_options`, `DEFAULT_PAR_CHUNK_BYTES = 256 KiB`).
- **Venturi Vertical / Columnar Engine:** Project RFC 6901 paths + array indices via Stage-1 Subtree Vaulting (with inline key prediction and hoisted 1-column specialization) into L1/L2 `ColumnBatch` SoA batches (`venturi`, including single-pass UTF-8 `&[u8]` `project_ndjson_bytes`, `project_ndjson_par_bytes`, `project_ndjson_with_config_bytes`, `58.7x` L1-transposed `CSA64` multi-predicate quorum/violation bitmasks via `SelectionMask::{quorum_at_least, at_most_violations}`, `0.039 ms` (`6.72G rows/s`) Fredkin `BitmaskPredicateTape` evaluation via `SelectionMask::eval_predicate_tape`, and Bonsai-2 dual-envelope Walsh–Hadamard + sign-flip (`WH-D`) preconditioned `Soft-L1 CSA64` vector/numeric similarity search via `WhSoftL1Index` pruning `99.68%` of vectors under `60x` outlier channels with `0` false negatives) and v2 `.tvs`/`.tvc` stripes (`DiskFile` + `BoundedFilePool`, `Mmap`, saturated-early-exit 512-bit Bloom / `JsonSig512` `ZoneMap`s with 3-valued Kleene dual-rail `StripeCatalog::eval_zone_map_kleene_tape`, `FOR`/`DELTA`/`RLE`/stack-hashed `INT_DICT`, `SparseU64Reader`, cross-signedness fused 1-bit sparse filter evaluation, direct code-indexed `GROUP BY`, `Arc`-backed `ColCache`, append-only hot tail, and Lazy Cracking).
- **Adaptive Tesla-Venturi-JSONC Router (`AdaptiveQuery`):** Automatic multi-engine query planner (`EngineRoute`) combining single-pass pre-Rule-0 sound Tesla document rejection (`TeslaDocReject`) -> single-read `HeaderFlags` + Rule 0 JSONC auto-fallback (`AutoFormat`, with zero-copy late-strip clock-gating on `/*`-free JSONC NDJSON) -> topology detection (`StreamVault` for root arrays / pretty-printed JSON) -> fixed 8 KiB L1D pilot selectivity calibration over pre-compiled predicate ROM masks (or online discounted multi-arm `KantorovichUcb1Router` via `AdaptiveQuery::{new_router, execute_with_router, execute_bytes_with_router}`) -> `TeslaDiode` vs `VenturiLaminar`.
- **Tesla-Venturi Hybrid Queries:** Prune structured columns in `VenturiStore` (`where_dict_eq`, typed `ZoneMap`s), run `ZoneMap`-pruned `top_k_{u64,i64,f64}` queries via SoA 4-ary `Heap4`, and filter raw text predicates with Tesla `JsonSig512`/`JsonMask` (`where_raw_contains`, zero-copy lowered onto `DictStr`), with optional on-demand cracking via `VenturiStore::open_lazy`.
- **Default Zero-DOM Graph Engine (`graph-simd` / `bpath-simd v0.3.0` + distilled `bpath-rs v0.5.0+` & `bpath-qft` kernels, or portable `graph` / `bpath v0.3.0`):** Project NDJSON edge lists (parallel SwissTable-interned `from_ndjson_edges`, `from_ndjson_edges_bytes`, parallel `from_ndjson_u32_edges`, `from_ndjson_u32_edges_bytes`, 1-pass dual-attribute `from_ndjson_dual_edges*`), shredded `VenturiStore` columns (`from_venturi_store` with direct `DictStr` code LUT), or GeoJSON `LineString`s (`from_geojson_linestrings`, `from_geojson_linestrings_bytes` with flat `CoordIndex` + cached `cos(lat)`) directly into `CsrGraph` via single-buffer zero-`memset` scatter without building a DOM. Includes `BiCsrGraph` (`shortest_path_bidirectional`), parallel symmetric 16-landmark `Landmarks` (`-50%` RAM on undirected graphs, `4.85x` faster build, 512-bit `AVX-512F` 8-wide `shortest_path_alt` **`0.026 ms/query`** & **`0.033 ms/query` `shortest_path_bidirectional_alt`**, 64-lane dynamic weight-decrease repair), **$O(1)$ dynamic street closures & live weight mutations with `0 ns` CSR/`Landmarks` rebuild** (`close_arc`, `close_undirected_edge`, `set_arc_weight`, `set_undirected_edge_weight_with_landmarks` — **`0.030–0.048 ms/step`**, **`841–1,112x` faster** than CSR+`Landmarks` rebuild), **`SignedJsonGraph` negative-weight routing** (SLF SPFA Bellman-Ford potentials + Johnson reweighting + negative-cycle detection), 8 B/arc `f32` `CompactGraph` (`-46.9%` RAM, `sssp_compact` `1.038 ms`), zero-alloc multi-core `solve_batch_into` / `solve_batch_compact_into` / `knn_csr` / Theorem-52 `od_rendezvous_sparse` & `od_cost_matrix_rendezvous_into`, automatic provably admissible GeoJSON A\* (`shortest_path_geo_astar`, `shortest_path_coords_astar`) & exact `StackExpansion` / `SV-GJK++` (`48 B` `DSS` 1-probe) GeoJSON polygon filters (`nodes_within_polygon_exact`, `nodes_within_convex_polygon_gjk` — **`0.142 ms` across `10k` nodes**), adaptive Bi-MitM constrained routing (`shortest_path_rcspp` & callback-driven lazy `implicit_bidir_rcspp`), edge-based turn penalties (`TurnTable`, `shortest_path_with_turns`), FIFO time-dependent routing (`PiecewiseLinearProfile`, `shortest_path_time_dependent`), `driving_distance`, `k_nearest`, SoA `Dial2` AVX-512 `voronoi` / `voronoi_into`, `od_cost_matrix_par`, `Radix16` Voronoi-pruned `fps_waypoints`, deterministic parallel `brandes_betweenness`, scale-calibrated Tesla valvular conduit, radial escape fields & network diodicity (`tesla_valve_graph`, `tesla_valve_calibrated_graph`, `route_tesla_escape`, `tesla_valve_turns`, `diodicity`), Venturi throat continuum cut + König minimum separator & tropical portal join (`venturi_throat_analyze`, `venturi_throat_join`, `venturi_bernoulli_graph`), sublinear 64-ary `HorizonVPAWS` capacitated/edge-disjoint multi-flow routing (`route_capacitated_flows_vpaws`, `route_disjoint_paths_vpaws`), algebraic `MicroCDCL` (`3-XOR` RREF Gaussian elimination + `1-UIP` + cardinality totalizers), single-pass $O(|V|+|E|)$ `Occ3Tree` XOR-leaf 2-core peeling (`peel_leaf_trees`), semi-discrete Wasserstein-1 Optimal Transport (`wasserstein1_ot`), multi-portal Laguerre tessellations (`multi_portal_laguerre`), capacity-balanced `2-switch` / Kempe `3-switch` graph partitioning (`balanced_partition`), canonical `graph6` codec & bit-parallel `POPCNT` motif auditing (`to_graph6`, `from_graph6`, `audit_motifs_bitparallel`), multi-waypoint geodesic `pseudotime`, and `AVX-512 VPOPCNTDQ` + LSD radix-sorted `PackBuilder::add_ndjson_auto_clustered`.

## Performance Highlights (`v0.9.0`, CachyOS, AMD Ryzen 7 255, AVX-512 vs `simdjson` AVX-512)

> Measured natively on `CachyOS` (`Linux 7.3.8-1-cachyos x86_64`, `AMD Ryzen 7 255 w/ Radeon 780M Graphics`, 5 cores / 10 threads, runtime-dispatched AVX-512BW, `tmpfs`, `2026-12-19`). Both use single-TU unity / `LTO=thin` `-march=native` (`-C target-cpu=native`) builds, equal thread counts (`threads=10`), pre-warmed persistent pools, and identical checksums ([benchmarks.md](docs/benchmarks.md)).

### Single-Document Parser vs Parser (`&[u8]` UTF-8 validated vs `&str` pre-validated)

| Workload | `tanukijson` (`&[u8]`) | `tanukijson` (`&str`) | `simdjson` (`AVX-512`) | Ratio (`&[u8]` / `&str`) |
| :--- | ---: | ---: | ---: | ---: |
| Stage 1 Structural Tokens (14-corpus geomean) | **`14.11 GB/s`** | **`15.09 GB/s`** | `13.91 GB/s` | **`1.01x`** / **`1.08x`** |
| Full DOM Parse (14-corpus geomean, `Tape`) | **`2.75 GB/s`** | **`2.81 GB/s`** | `2.73` padded / `2.30` unpad | **`1.01x`** / **`1.03x`** pad (**`1.20x`** / **`1.22x`** unpad) |
| SIMD Minify (14-corpus geomean) | `24.78 GB/s` | **`28.35 GB/s`** | `27.64 GB/s` | `0.90x` / **`1.03x`** |
| Compact Serialize DOM (14-corpus geomean, `Tape`) | `(from Tape)` | **`3.46 GB/s`** | `1.91 GB/s` | **`1.81x`** (2-way pipelined `write_f64_pair_ptr`) |
| `distinct_user_id` (`twitter.json`, 115 IDs) | `8.75 GB/s` (`tok`) | `9.43 GB/s` (`tok`) | `9.56 GB/s` (`od`) | `0.92x` / `0.99x` (`tape`: `3.98` vs `dom` `4.43`) |
| `top_tweet` (`twitter.json`) | `8.97 GB/s` (`tok`) | **`9.65 GB/s`** (`tok`) | `9.51 GB/s` (`od`) | `0.94x` / **`1.01x`** (`tape`: `4.45` vs `dom` `4.47`) |
| `find_tweet` (`twitter.json`) | `13.67 GB/s` (`tok`) | **`15.06 GB/s`** (`tok`) | `13.74 GB/s` (`od`) | `0.99x` / **`1.10x`** (`tape`: **`5.16`** vs `dom` `4.62`) |
| `partial_tweets` (`twitter.json`, 100 docs) | `8.39 GB/s` (`tok`) | `9.22 GB/s` (`tok`) | `9.32 GB/s` (`od`) | `0.90x` / `0.99x` |
| JSON Pointer (`twitter` / `citm`) | **`12.05`** (`lazy`) / **`15.10 GB/s`** (`tok`) | **`13.37`** (`lazy`) / **`15.80 GB/s`** (`tok`) | `8.70` / `14.39` (`od`) | **`1.39x`**/**`1.05x`** (`&[u8]`), **`1.54x`**/**`1.10x`** (`&str`) |
| `canada_coords` (`canada.json`, `for_each_f64_pair`) | **`1.80 GB/s`** (`pair`) | **`1.77 GB/s`** (`pair`) | `1.43 GB/s` (`od`) | **`1.26x`** / **`1.24x`** (generic: `1.50` / `1.52 GB/s`) |

> **Fused Keiser-Lemire UTF-8 validation + Stage-2 token wins:** `tanukijson` fuses `AVX-512BW` / `AVX2` / `NEON` Keiser-Lemire UTF-8 validation directly into Stage 1, leading `simdjson` AVX-512 on Stage 1 (`14.11` `&[u8]` / `15.09` `&str` vs `13.91 GB/s` = `1.01x` / `1.08x`), DOM parsing (`2.75` / `2.81` vs `2.73` padded / `2.30` unpadded = `1.20x` / `1.22x` unpadded), Minify (`28.35` vs `27.64 GB/s` `&str`), and Compact Serialize (`3.46` vs `1.91 GB/s` = `1.81x`). On `Q4` on-demand queries, `tanukijson` matches or beats `simdjson` across the board (`top_tweet` `9.65`, `find_tweet` `15.06`, JSON Pointer `twitter` `13.37` = `1.54x` & `citm` `15.80` = `1.10x`, `canada_coords` `1.80` = `1.26x`).

### Multi-Document NDJSON Parser vs Parser (`&[u8]` UTF-8 validated, persistent `10T` pool)

| Workload | `tanukijson` `1T` / `10T` | `simdjson` `1T` / `10T` | Ratio (`1T` / `10T`) |
| :--- | ---: | ---: | ---: |
| `amazon_cellphones_100x` (`27.77 MB`, `HashMap` merge) | **`5.29`** / **`31.30 GB/s`** | `4.04` / `20.83 GB/s` | **`1.31x`** / **`1.50x`** (`tok_1t_str`: **`5.56 GB/s`**) |
| `ndjson_400k` full `SUM` (`39.15 MB`) | `4.20` / **`23.21 GB/s`** | `4.34` / `18.67 GB/s` | `0.97x` / **`1.24x`** (`Venturi T1`: `2.71` / `16.19 GB/s`) |
| `ndjson_400k` selective `0.5%` (full parse) | `3.55` / **`19.61 GB/s`** | `3.91` / `17.16 GB/s` | `0.91x` / **`1.14x`** |
| `ndjson_400k` selective agg (`0.5%` & `>5000`, full parse) | **`4.14`** / **`22.95 GB/s`** | `3.96` / `16.72 GB/s` | **`1.05x`** / **`1.37x`** |
| `ndjson_400k` hybrid `status=="ok" && msg.contains("nvme0")` (full parse parity) | **`3.20`** / **`17.61 GB/s`** | `3.09` / `13.74 GB/s` | **`1.04x`** / **`1.28x`** |

### Built-In Zero-Dep Typed Codec (`tanukijson::codec` + `derive_json!`, `codec_bench`)

| Workload (`codec_bench`, zero external crates) | Latency / Time | Throughput | Notes |
| :--- | ---: | ---: | :--- |
| Single `Order<'a>` (`165 B`, 8 fields) `from_slice` | **`90.3 ns/doc`** | **`1.83 GB/s`** | Fused Stage-1 UTF-8 + 1-inst key match + zero-copy `&'a str` |
| Single `Order<'a>` (`165 B`, 8 fields) `to_vec_into` | **`37.2 ns/doc`** | **`4.44 GB/s`** | Compile-time pre-quoted `{"field":` stores + whole-pass AVX-512 |
| Typed NDJSON `for_each_ndjson` (`200k` rows, `28.62 MiB`, `1T`) | **`12.66 ms`** | **`2.37 GB/s`** (`15.8 M rows/s`) | Zero-alloc streaming over 64 KiB Stage-1 windows |
| Typed NDJSON `decode_ndjson` / `decode_ndjson_par` (`1T` / `10T`) | `15.71` / **`4.86 ms`** | `1.91` / **`6.18 GB/s`** (**`41.2 M rows/s`**) | Zero-copy `Vec<Order<'_>>` across `WorkerPool` |
| Typed NDJSON `encode_ndjson_into` / `encode_ndjson_par` (`1T` / `10T`) | `6.51` / **`4.52 ms`** | `4.61` / **`6.64 GB/s`** (**`44.3 M rows/s`**) | Single upfront reservation + whole-pass AVX-512 |
| GeoJSON Ring (`Vec<[f64; 2]>`, `100k` pairs) `from_slice` / `to_vec_into` | **`2.04`** / **`2.27 ms`** | **`1.27`** / **`1.14 GB/s`** | `for_each_f64_pair` + 2-way pipelined `write_f64_pair_ptr` |

### Optional Accelerators on `ndjson_400k` (Tesla, Venturi Tier 2, Tesla-Venturi Hybrid, `AdaptiveQuery`)

> Different workload classes from raw full-JSON parsing: **Tesla** prefilters bytes or queries `.tvj` packs; **Venturi Tier 2** queries a pre-ingested columnar store (`ingest`: **`10.80 ms`**, **`3.62 GB/s`**); **`AdaptiveQuery`** runs Rule 0 JSONC check + 64-line L1 pilot selectivity routing.

| Engine / Mode | Workload | Throughput / Latency | Notes |
| :--- | :--- | ---: | :--- |
| Tesla Streaming (`JsonMask` + `LazyOndemand`) | Selective `0.5%` / Agg / Hybrid | **`15.61`** / **`71.49`**, **`15.70`** / **`70.85`**, **`28.42`** / **`76.45 GB/s`** (`1T` / `10T`) | Zero build cost (`nib_1t`: **`40.07 GB/s`**; `sel_fast_mt` **`73.19`**, `agg_fast_mt` **`70.11`**) |
| Tesla `.tvj` PackStore (`Clustered-64K`) | Selective `0.5%` (`JsonSig512`) | **`176.87 GB/s`** (`0.51%` read) | One-time build: `54.49 ms` (`Block-64K`: build `35.56 ms`, query **`14.72 GB/s`**, `99.99%` read) |
| Venturi Tier 2 (`VenturiStore`) | Selective `0.5%` / Agg | **`2,404.97`** / **`1,814.26 GB/s`** | Pre-ingested (`ingest`: **`10.88 ms`** / **`3.60 GB/s`**) |
| **Tesla-Venturi Hybrid** (`DictStr` + `JsonSig512`) | `status=="ok" && msg.contains("nvme0")` | **`1,795.19 GB/s`** (`0.34%` read) | Zero-copy `RawContains -> DictStr` lowering; `open_lazy` `25.82 ms` first / `3.78 GB/s` warm |
| **`AdaptiveQuery`** (Pre-Rule-0 + 8 KiB L1D pilot) | Dense / Sparse `0.5%` / Hybrid (`1T` / `10T`) | **`2.13`** / **`11.27`**, **`18.10`** / **`66.60`**, **`16.59`** / **`62.95 GB/s`** | `SharedBigram23` + ROM masks (**`2.22x`** `sparse 1T`, **`45x`** JSONC doc-reject, **`14.6x`** late-strip JSONC NDJSON) |

### Default Zero-DOM Graph Engine (`graph-simd` / `bpath-simd v0.3.0`, auto-detected `AVX-512`)

| Workload (`graph_bench`, `bpath-simd v0.3.0`, `kernel: avx512`) | Latency / Throughput | Notes |
| :--- | ---: | :--- |
| Zero-DOM Venturi -> `CsrGraph` (`50,176` nodes, `199,808` CSR arcs) | **`4.70 ms`** (**`579.04 MB/s`**) | Parallel Venturi projection, zero DOM |
| `shortest_path` / `shortest_path_bidirectional` (corner-to-corner) | **`1.266 ms`** / **`1.411 ms`** | Auto-selected exact integer `dial2` / `BiCsrGraph` |
| **`Landmarks(16)` `ALT` / `Bi-ALT`** (`0 -> 50,175`) | **`0.026 ms`** / **`0.033 ms`** | **`48.7x` faster** than Dijkstra (parallel symmetric build **`25.80 ms`**, `-50%` RAM) |
| **`CompactGraph`** (`f32` 8 B/arc, **`1.72 MiB` vs `3.24 MiB` CSR**) | **`1.093 ms`** `sssp` / **`2.967 ms`** `sp` | **`-46.9%` graph RAM** via 8 B/arc `f32` CSR |
| Turn Penalties (`TurnTable`) / Time-Dependent (`PiecewiseLinearProfile`) | **`12.505 ms`** / **`5.242 ms`** | Edge-expanded turns (`cost=12758`) & FIFO piece-wise linear |
| `k_nearest (k=500)` / `driving_distance (budget=800, 983 nodes)` | **`0.010 ms`** / **`0.025 ms`** | Generation-stamped sparse TLS `Workspace` |
| `voronoi` / `voronoi_into` (`64` seeds, full 50k graph) | **`1.491 ms`** / **`1.738 ms`** | SoA `Dial2` AVX-512 multi-source partitioning |
| `od_cost_matrix_par` (`64x64 = 4,096` pairs, `budget=4000`) | **`9.01 ms`** | Lock-free multi-core `WorkerPool` fan-out (`1536` reachable) |
| GeoJSON `FeatureCollection` (`10k` nodes, `39.6k` arcs, `HaversineMetersInt`) | **`2.26 ms`** ingest / **`0.185 ms`** route | Flat `CoordIndex` + cached `cos(lat)`; `geo_astar` `0.775 ms` (`21,087 m`, `199` hops) |
| **Dynamic $O(1)$ Closure + `Bi-ALT`** (`close_undirected_edge` + route) | **`0.030–0.048 ms/step`** (**`841–1,112x`** vs rebuild) | **`0 ns` CSR & `Landmarks` rebuild** vs `25.22–53.89 ms` full rebuild |
| **Venturi `CSA64` Quorum Sieve** (`262k` rows × `16` preds, `>= 10`) | **`0.040 ms`** (**`58.7x`** vs `2.352 ms` scalar) | 64-lane vertical Carry-Save Adder + L1 256-word tiling |
| **Fredkin `BitmaskPredicateTape`** (`262k` rows, `8` vars, `6` ops) | **`0.039 ms`** (**`6.72G rows/s`**) | Hash-consed `IteDag` + Kleene dual-rail `(may_true, may_false)` + `PROVEN UNSAT` |
| **Bonsai-2 `WH-D` `Soft-L1 CSA64`** (`16k × 16-D`, `60x` outlier) | **`0.051 ms`** (**`3.2x`** vs `0.164 ms` brute-force) | Crest `12.9 -> 1.0`; prunes **`99.68%`** (`53/16,384` exact evals, `0` false negatives) |
| **GeoJSON `SV-GJK++` `48 B` `DSS`** (`10k` nodes vs convex polygon) | **`0.142 ms`** (**`14.2 ns/node`**) | **`9,898/9,900` (`99.98%`)** exterior nodes exit in `O(1)` 1-probe `DSS` |
| **`Occ3` 2-Core Peel / `pseudotime` (`16` wp `f32`) / `3-Switch` OT (`8` shards)** | **`4.24 ms`** / **`30.21 ms`** / **`101.88 ms`** | `50,176`-node grid (`20` pseudotime iters; `250` `2-switch` + `6` Kempe `3-switch`) |
| **`solve_batch` (`16×50k`) / `knn_csr` (`128×16`) / `SignedJsonGraph` (`5k`)** | **`2.79 ms`** / **`0.30 ms`** / **`0.37 ms`** build | Zero-alloc `WorkerPool` batch SSSP, $k$-NN CSR & SPFA+Johnson (`sp` `0.203 ms`) |
| `PackBuilder::add_ndjson_auto_clustered` (`40k` docs, zero `route_key`) | **`0.050 ms`** query (**`3.1x`** vs unclustered `0.153 ms`) | Build **`16.06 ms`** (`AVX-512BW` Gray64 + LSD radix + 4-slot `VPOPCNTDQ` ring); prunes **`54/77`** blocks |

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

See [Benchmarks & Comparisons](docs/benchmarks.md) for the full 14-corpus breakdown, `codec_bench`, `json_bench`, `tesla_bench`, `venturi_bench`, `graph_bench`, and methodology.

## Install

100% zero third-party dependencies across **all** feature combinations (`tanukijson`, `bpath`, and `bpath-simd` are all first-party crates (AGPL-3.0 + Commercial) with zero external dependencies):

```toml
# Default (std, dom, query, tesla, venturi, graph-simd -> bpath-simd v0.3.0 + built-in codec)
tanukijson = "0.9.0"

# Minimal 0-crate #![no_std] + alloc core (tape, ondemand, minify, writer, jsonc, codec + derive_json!)
tanukijson = { version = "0.9.0", default-features = false }

# Portable AVX2-free graph engine (bpath v0.3.0 instead of bpath-simd v0.3.0)
tanukijson = { version = "0.9.0", default-features = false, features = ["graph"] }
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

// 6. Zero-dependency typed structs (zero-copy &str + 0 proc-macros)
use tanukijson::codec::{from_slice, to_string};
use tanukijson::derive_json;
derive_json! {
    #[derive(Debug, PartialEq)]
    pub struct User<'a> {
        pub id: u64,
        pub name: &'a str,
    }
}
let u: User<'_> = from_slice(br#"{"id":42,"name":"ada"}"#).unwrap();
assert_eq!(to_string(&u).unwrap(), r#"{"id":42,"name":"ada"}"#);
```

## Documentation

- [Architecture & Modules](docs/architecture.md) — Stage 1/Stage 2 layout, feature matrix, and local check commands
- [Tesla Valve Guide](docs/tesla-valve.md) — Diodic NDJSON masks, `.tvj` pack indexing, and when to use each layer
- [Venturi Architecture Guide](docs/venturi.md) — Vertical SoA projection, shredded `.tvs` stripes, Zone Maps, and Lazy Cracking
- [Benchmarks & Comparisons](docs/benchmarks.md) — Apples-to-apples `simdjson` comparison, `codec_bench`, `json_bench`, `tesla_bench`, `venturi_bench`, `graph_bench`, and methodology
- [Changelog](CHANGELOG.md) — Release history through `0.9.0`
- [API Reference](https://docs.rs/tanukijson) — Complete crate docs on `docs.rs`

## License

Copyright 2026 Dan Alec. Dual-licensed under **GNU AGPL-3.0-only** ([`LICENSE`](LICENSE)) for open-source use, or a **commercial license** for closed-source / proprietary / SaaS deployments (contact `danalec@gmail.com`). See [COPYING](COPYING) and [NOTICE](NOTICE).

## Star history

<a href="https://star-history.com/#danalec/tanukijson&Date">
<picture>
<source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=danalec/tanukijson&type=Date&theme=dark">
<source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=danalec/tanukijson&type=Date">
<img alt="Star History Chart" src="https://api.star-history.com/svg?repos=danalec/tanukijson&type=Date&theme=dark">
</picture>
</a>
