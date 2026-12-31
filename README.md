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
  <a href="LICENSE-COMMERCIAL.md"><img src="https://img.shields.io/badge/License-AGPL--3.0%20or%20Commercial-blue.svg" alt="License: AGPL-3.0 or Commercial" /></a>
</p>

Fast, self-contained JSON engine written in **100% zero-third-party-dependency Rust** across every feature combination (`--no-default-features`, `default`, and `--all-features`). At runtime it automatically dispatches the fastest SIMD kernels available on your CPU (AVX-512, AVX2, SSE4.2, ARM64 NEON, WebAssembly `simd128`, or portable 64-bit SWAR) and scales across cores with a built-in `WorkerPool`.

## Highlights

- **100% Zero Third-Party Crates (`#![no_std] + alloc` & `std`):** `default-features = false` builds a 0-crate bare-metal & WASM core (`tape`, `ondemand`, `minify`, `writer`, `jsonc`, `codec`, `bitmask_tape`, `Occ3Tree`, `geo_exact`); default features add only first-party `bpath-simd v0.3.0`.
- **Fused Single-Pass SIMD JSON + UTF-8:** Runtime-dispatched `AVX-512BW` / `AVX2` / `NEON` / `WASM simd128` / SWAR Keiser-Lemire UTF-8 validation fused directly into Stage-1 tokenization, `Tape` / `FlatArena` / `Arena` DOMs, lazy on-demand cursors, RFC 6901/9535 queries, `minify`, and SIMD JSONC + RFC 7396 Merge Patch.
- **Built-In Typed Codec (`codec` + `derive_json!`):** Zero `serde`, zero proc-macros — compile-time speculative `"field":` matching & fused pointer stores (`37.2 ns` encode, `90.3 ns` zero-copy decode, `44.3M rows/s` parallel NDJSON).
- **Tesla Valve & Venturi Columnar Accelerators:** Zero-false-negative SIMD prefiltering (`JsonMask`, `SharedBigram23`, `.tvj` packs), Stage-1 Subtree Vaulting into L1/L2 `ColumnBatch` SoA & v2 `.tvs` stripes (`VenturiStore` + Lazy Cracking), `AdaptiveQuery` (Rule 0 + `KantorovichUcb1Router`), Fredkin Kleene dual-rail `BitmaskPredicateTape`, and Bonsai-2 `WH-D` `Soft-L1 CSA64` vector search.
- **Zero-DOM Graph & Exact GeoJSON Spatial Engine (`graph-simd` / `graph`):** Direct NDJSON / `VenturiStore` / GeoJSON projection into `CsrGraph`, `CompactGraph`, symmetric `Landmarks` (`ALT`/`Bi-ALT`), $O(1)$ dynamic street closures (`0 ns` rebuild), `SignedJsonGraph`, constrained Bi-MitM routing, `Occ3Tree` peeling, Wasserstein-1 OT + Kempe `3-switch` partitioning, `graph6` + `POPCNT` motifs, `pseudotime`, and `StackExpansion` + `SV-GJK++` (`48 B` `DSS`).

<details>
<summary><b>Core Parser, SIMD UTF-8, Codec, Queries &amp; JSONC details</b></summary>

- **Fused Keiser-Lemire SIMD UTF-8 Validation:** Runtime-dispatched `AVX-512BW` / `AVX2` / `NEON` / `WASM simd128` / 64-bit SWAR state machines fused into Stage 1 (`json_scan`) across `&[u8]` entry points (`minify_bytes_checked`, `parse_tape_bytes_into`, `parse_flat_bytes_into`, `TokenOndemand::from_bytes`, `LazyOndemand::from_bytes`, `codec::from_slice`, `for_each_ndjson_*_bytes`, `project_ndjson*_bytes`, and standalone `validate_utf8`).
- **`#![no_std] + alloc` Core:** Bare-metal (`x86_64-unknown-none`, `aarch64-unknown-none`, `wasm32-unknown-unknown`) core including `tape`, `ondemand`, `minify`, `writer`, `jsonc`, `codec`, `#![no_std]` Fredkin `BitmaskPredicateTape` (`IteDag` + Kleene dual-rail + `PROVEN UNSAT`/CEC), `Occ3Tree` (`33.3 KiB` L1, `262,144` slots) + `EpochSparseMap`, and `#![no_std]` Shewchuk/Dekker `StackExpansion` + `SV-GJK++` (`geo_exact`), with optional `dom` and `query`.
- **Built-In Typed Codec (`tanukijson::codec` + `derive_json!`):** Structs, newtypes, tuple structs, generics, unit/externally/internally-tagged enums, `#[json(rename, alias, default, skip_serializing_if_none, skip)]`, 64 KiB `O(1)` streaming `io::Read`/`io::Write`, `NonZero*`/`Duration`/`FlatArena`/`Tape`/`Arena` bridges, and exact `line`/`col`/`path` diagnostics.
- **Tape, DOM & On-Demand:** Zero-copy 8 B/word `Tape`, reusable SOA `FlatArena`, interned `Arena`, and bitmask-speed `TokenOndemand`, `LazyOndemand`, `Ondemand`, and `KeyChoker`.
- **Standard Queries & Fast Output:** RFC 6901 JSON Pointer & RFC 9535 JSONPath (including zero-DOM streaming `CompiledJsonPath::query_ondemand_raw` / `for_each_ondemand`), zero-rescan borrowed serialization, 2-way software-pipelined `write_f64_pair_ptr`, SIMD `minify`, `JsonWriter`, and auto-flushing `JsonIoWriter`.
- **SIMD JSONC, Rule 0 `AutoFormat` & RFC 7396 Merge Patch (`jsonc`):** `AVX-512BW` (64 B/iter `vpshufb`) / `AVX2` / `NEON` / `WASM simd128` / SWAR offset-preserving BOM, comment, and trailing-comma stripping (`strip_jsonc`, `strip_jsonc_in_place`), branchless `prefix_xor` `is_jsonc_candidate`, Rule 0 `parse_*_auto*`, surgical comment-preserving edits (`set_jsonc_field`, `remove_jsonc_field`), and `merge_patch_json*`.

</details>

<details>
<summary><b>Tesla Valve, Venturi Columnar, Fredkin Kleene Tape &amp; Bonsai-2 WH-D details</b></summary>

- **Tesla Valve NDJSON Prefiltering (`tesla`):** `SharedBigram23` 2-load adjacent-bigram `AVX-512BW`/`AVX2` kernel for 2–3 literal arms, single-pass fused guard-byte document rejection (`probe_doc_reject`), 64-lane `CSA64` $K$-of-$M$ quorum & `AVX-512 VPOPCNTDQ` fuzzy `JsonSig512` pack pruning (`PackStore::{query_quorum, block_query_quorum, query_fuzzy, block_query_fuzzy}`), 3-valued Kleene dual-rail arbitrary boolean (`NOT`/`XOR`/`ITE`) `BitmaskPredicateTape` block & per-doc pruning (`PackStore::{query_predicate_tape, block_query_predicate_tape}` with `0` false negatives + `PROVEN UNSAT` short-circuit), and canonical-order parallel line-numbered scanning (`par_for_each_matching_line_with_options`).
- **Venturi Vertical / Columnar Engine (`venturi`):** Tier 1 Stage-1 Subtree Vaulting into L1/L2 `ColumnBatch` SoA (`project_ndjson*_bytes`, `58.7x` `CSA64` `SelectionMask::{quorum_at_least, at_most_violations}`, `0.039 ms` (`6.72G rows/s`) Fredkin `SelectionMask::eval_predicate_tape`) and Tier 2 v2 `.tvs`/`.tvc` stripes (`DiskFile` + `BoundedFilePool`, `Mmap`, 512-bit Bloom / `JsonSig512` `ZoneMap`s with 3-valued Kleene `StripeCatalog::eval_zone_map_kleene_tape`, `FOR`/`DELTA`/`RLE`/`INT_DICT`, `SparseU64Reader`, code-indexed `GROUP BY`, `ZoneMap`-pruned `Heap4` `top_k_*`, `Arc`-backed `ColCache`, hot tail, and Lazy Cracking via `VenturiStore::open_lazy`).
- **Bonsai-2 `WH-D` `Soft-L1 CSA64` Vector Search (`WhSoftL1Index`):** Dyadic Walsh–Hadamard + sign-flip preconditioning (`wh_signflip_fwd_f64`, `wh_signflip_inv_f64`) + exact Parseval-convex dual envelopes + 6-plane vertical `CSA64` bit-plane strikes (`query_within_budget`, `query_top_k`) pruning `99.68%` of vectors under `60x` outlier channels with `0` false negatives.
- **Adaptive Router (`AdaptiveQuery`):** Single-pass pre-Rule-0 `TeslaDocReject` -> `HeaderFlags` + Rule 0 `AutoFormat` (with late-strip clock-gating on `/*`-free JSONC NDJSON) -> `StreamVault` -> fixed 8 KiB L1D pilot or online discounted multi-arm `KantorovichUcb1Router` (`AdaptiveQuery::{new_router, execute_with_router, execute_bytes_with_router}`) -> `TeslaDiode` vs `VenturiLaminar`.

</details>

<details>
<summary><b>Zero-DOM Graph Engine, Dynamic Closures, OT 3-Switch &amp; GeoJSON SV-GJK++ details</b></summary>

- **Zero-DOM Ingestion & Compact Layouts (`graph-simd` / `bpath-simd v0.3.0` or portable `graph` / `bpath v0.3.0`):** Single-buffer zero-`memset` CSR scatter from NDJSON (`from_ndjson_edges*`, `from_ndjson_u32_edges*`, 1-pass dual-attribute `from_ndjson_dual_edges*`), `VenturiStore` (`from_venturi_store` with direct `DictStr` LUT), or GeoJSON `LineString`s (`from_geojson_linestrings*` with flat `CoordIndex` + cached `cos(lat)`), plus `BiCsrGraph` and 8 B/arc `f32` `CompactGraph` (`-46.9%` RAM).
- **Routing, Dynamic Mutations & Signed Graphs:** Parallel symmetric 16-landmark `Landmarks` (`-50%` RAM, `4.85x` build, `AVX-512F` `ALT` `0.026 ms` & `Bi-ALT` `0.033 ms`, 64-lane weight-decrease repair), **$O(1)$ dynamic street closures with `0 ns` CSR/`Landmarks` rebuild** (`close_arc`, `close_undirected_edge`, `set_arc_weight`, `set_undirected_edge_weight_with_landmarks` — `841–1,112x` faster than rebuild), `SignedJsonGraph` (SLF SPFA + Johnson reweighting), `shortest_path_geo_astar`, `TurnTable`, FIFO `PiecewiseLinearProfile`, adaptive Bi-MitM `shortest_path_rcspp` & lazy `implicit_bidir_rcspp`.
- **Batch, Fluidics, OT & Combinatorial Solvers:** Zero-alloc `WorkerPool` `solve_batch_into`, `knn_csr`, Theorem-52 `od_rendezvous_sparse` & `od_cost_matrix_rendezvous_into`, `voronoi_into`, `fps_waypoints`, deterministic parallel `brandes_betweenness`, scale-calibrated `tesla_valve_*` + radial `route_tesla_escape` + `diodicity`, `venturi_throat_*`, sublinear 64-ary `HorizonVPAWS` multi-flow routing, algebraic `MicroCDCL` (`3-XOR` RREF + `1-UIP`), `Occ3Tree` XOR-leaf 2-core peeling (`peel_leaf_trees`), semi-discrete `wasserstein1_ot`, `multi_portal_laguerre`, `2/3-switch` `balanced_partition`, canonical `graph6` (`to_graph6`, `from_graph6`) + bit-parallel `POPCNT` `audit_motifs_bitparallel`, multi-waypoint `pseudotime`, and `AVX-512 VPOPCNTDQ` + LSD radix `PackBuilder::add_ndjson_auto_clustered`.
- **Exact GeoJSON Spatial Certifiers (`geo_exact`):** `#![no_std]` 48-limb Shewchuk/Dekker `StackExpansion` (`orient2d_sign_exact`, `orient3d_sign_exact`, `point_in_polygon_exact`, `segments_intersect_exact`) and `SV-GJK++` with `48 B` `SimplexCache48` 1-probe `DSS` (`sv_gjk_convex_polygons_2d`, `sv_gjk_polytope_box_certify_3d`, `JsonGraph::{nodes_within_polygon_exact, nodes_within_convex_polygon_gjk}`).

</details>

## Performance Highlights (`v0.10.0`, CachyOS, AMD Ryzen 7 255, AVX-512)

> Measured natively on bare-metal `CachyOS` (`AMD Ryzen 7 255`, 5 cores / 10 threads, runtime-dispatched `AVX-512BW`, `tmpfs`, `-C target-cpu=native`, equal thread pools, verified identical checksums — full breakdown in [docs/benchmarks.md](docs/benchmarks.md)).

| Category | Highlight Workload | `tanukijson` | Baseline / Reference |
| :--- | :--- | ---: | :--- |
| **Core SIMD** | Stage 1 tokens / Full `Tape` DOM (14-corpus geomean) | **`14.11`** / **`2.75 GB/s`** (`&[u8]`) | `13.91` / `2.73` (`2.30` unpad) `simdjson` AVX-512 |
| **Core SIMD** | Compact Serialize (`Tape`) / SIMD Minify (`&str`) | **`3.46`** / **`28.35 GB/s`** | **`1.81x`** / **`1.03x`** vs `simdjson` AVX-512 |
| **NDJSON `10T`** | `amazon_cellphones_100x` / `ndjson_400k` full `SUM` | **`31.30`** / **`23.21 GB/s`** | **`1.50x`** / **`1.24x`** vs `simdjson` `10T` pool |
| **Typed Codec** | Single `Order<'a>` encode / `encode_ndjson_par` (`10T`) | **`37.2 ns`** (`4.44 GB/s`) / **`6.64 GB/s`** | **`44.3M rows/s`**, zero external crates |
| **Tesla / Venturi** | Tesla stream (`10T`) / `VenturiStore` T2 / Hybrid T2 | **`76.45`** / **`2,405`** / **`1,795 GB/s`** | `0.34%` read on Hybrid; `ingest` `3.60 GB/s` |
| **Bit-Parallel** | `CSA64` Quorum (`262k×16`) / Fredkin Tape (`262k`, 8 vars) | **`0.040 ms`** (`58.7x`) / **`0.039 ms`** | **`6.72G rows/s`**; Kleene `0` false negatives |
| **Vector & Geo** | Bonsai-2 `WH-D` `Soft-L1` (`16k×16D`, `60x` outlier) / `SV-GJK++` (`10k`) | **`0.051 ms`** (`3.2x`) / **`0.142 ms`** | `99.68%` pruned / `99.98%` 1-probe `DSS` exits |
| **Graph Engine** | `Landmarks(16)` `ALT` / Dynamic $O(1)$ closure + `Bi-ALT` | **`0.026 ms`** / **`0.030–0.048 ms`** | **`48.7x`** vs Dijkstra / **`841–1,112x`** vs rebuild |

<details>
<summary><b>Single-Document Parser vs simdjson AVX-512 (14-corpus geomean &amp; Q4 queries)</b></summary>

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

</details>

<details>
<summary><b>Multi-Document NDJSON Parser vs simdjson AVX-512 (1T &amp; 10T persistent pools)</b></summary>

| Workload (`&[u8]` UTF-8 validated) | `tanukijson` `1T` / `10T` | `simdjson` `1T` / `10T` | Ratio (`1T` / `10T`) |
| :--- | ---: | ---: | ---: |
| `amazon_cellphones_100x` (`27.77 MB`, `HashMap` merge) | **`5.29`** / **`31.30 GB/s`** | `4.04` / `20.83 GB/s` | **`1.31x`** / **`1.50x`** (`tok_1t_str`: **`5.56 GB/s`**) |
| `ndjson_400k` full `SUM` (`39.15 MB`) | `4.20` / **`23.21 GB/s`** | `4.34` / `18.67 GB/s` | `0.97x` / **`1.24x`** (`Venturi T1`: `2.71` / `16.19 GB/s`) |
| `ndjson_400k` selective `0.5%` (full parse) | `3.55` / **`19.61 GB/s`** | `3.91` / `17.16 GB/s` | `0.91x` / **`1.14x`** |
| `ndjson_400k` selective agg (`0.5%` & `>5000`, full parse) | **`4.14`** / **`22.95 GB/s`** | `3.96` / `16.72 GB/s` | **`1.05x`** / **`1.37x`** |
| `ndjson_400k` hybrid `status=="ok" && msg.contains("nvme0")` (full parse parity) | **`3.20`** / **`17.61 GB/s`** | `3.09` / `13.74 GB/s` | **`1.04x`** / **`1.28x`** |

</details>

<details>
<summary><b>Built-In Zero-Dep Typed Codec (tanukijson::codec + derive_json!, codec_bench)</b></summary>

| Workload (`codec_bench`, zero external crates) | Latency / Time | Throughput | Notes |
| :--- | ---: | ---: | :--- |
| Single `Order<'a>` (`165 B`, 8 fields) `from_slice` | **`90.3 ns/doc`** | **`1.83 GB/s`** | Fused Stage-1 UTF-8 + 1-inst key match + zero-copy `&'a str` |
| Single `Order<'a>` (`165 B`, 8 fields) `to_vec_into` | **`37.2 ns/doc`** | **`4.44 GB/s`** | Compile-time pre-quoted `{"field":` stores + whole-pass AVX-512 |
| Typed NDJSON `for_each_ndjson` (`200k` rows, `28.62 MiB`, `1T`) | **`12.66 ms`** | **`2.37 GB/s`** (`15.8 M rows/s`) | Zero-alloc streaming over 64 KiB Stage-1 windows |
| Typed NDJSON `decode_ndjson` / `decode_ndjson_par` (`1T` / `10T`) | `15.71` / **`4.86 ms`** | `1.91` / **`6.18 GB/s`** (**`41.2 M rows/s`**) | Zero-copy `Vec<Order<'_>>` across `WorkerPool` |
| Typed NDJSON `encode_ndjson_into` / `encode_ndjson_par` (`1T` / `10T`) | `6.51` / **`4.52 ms`** | `4.61` / **`6.64 GB/s`** (**`44.3 M rows/s`**) | Single upfront reservation + whole-pass AVX-512 |
| GeoJSON Ring (`Vec<[f64; 2]>`, `100k` pairs) `from_slice` / `to_vec_into` | **`2.04`** / **`2.27 ms`** | **`1.27`** / **`1.14 GB/s`** | `for_each_f64_pair` + 2-way pipelined `write_f64_pair_ptr` |

</details>

<details>
<summary><b>Optional Accelerators on ndjson_400k (Tesla, Venturi Tier 2, Hybrid &amp; AdaptiveQuery)</b></summary>

> Different workload classes from raw full-JSON parsing: **Tesla** prefilters bytes or queries `.tvj` packs; **Venturi Tier 2** queries a pre-ingested columnar store (`ingest`: **`10.88 ms`**, **`3.60 GB/s`**); **`AdaptiveQuery`** runs Rule 0 JSONC check + 8 KiB L1 pilot / online `KantorovichUcb1Router` selectivity routing.

| Engine / Mode | Workload | Throughput / Latency | Notes |
| :--- | :--- | ---: | :--- |
| Tesla Streaming (`JsonMask` + `LazyOndemand`) | Selective `0.5%` / Agg / Hybrid | **`15.61`** / **`71.49`**, **`15.70`** / **`70.85`**, **`28.42`** / **`76.45 GB/s`** (`1T` / `10T`) | Zero build cost (`nib_1t`: **`40.07 GB/s`**; `sel_fast_mt` **`73.19`**, `agg_fast_mt` **`70.11`**) |
| Tesla `.tvj` PackStore (`Clustered-64K`) | Selective `0.5%` (`JsonSig512`) | **`176.87 GB/s`** (`0.51%` read) | One-time build: `54.49 ms` (`Block-64K`: build `35.56 ms`, query **`14.72 GB/s`**, `99.99%` read) |
| Venturi Tier 2 (`VenturiStore`) | Selective `0.5%` / Agg | **`2,404.97`** / **`1,814.26 GB/s`** | Pre-ingested (`ingest`: **`10.88 ms`** / **`3.60 GB/s`**) |
| **Tesla-Venturi Hybrid** (`DictStr` + `JsonSig512`) | `status=="ok" && msg.contains("nvme0")` | **`1,795.19 GB/s`** (`0.34%` read) | Zero-copy `RawContains -> DictStr` lowering; `open_lazy` `25.82 ms` first / `3.78 GB/s` warm |
| **`AdaptiveQuery`** (Pre-Rule-0 + 8 KiB L1D pilot) | Dense / Sparse `0.5%` / Hybrid (`1T` / `10T`) | **`2.13`** / **`11.27`**, **`18.10`** / **`66.60`**, **`16.59`** / **`62.95 GB/s`** | `SharedBigram23` + ROM masks (**`2.22x`** `sparse 1T`, **`45x`** JSONC doc-reject, **`14.6x`** late-strip JSONC NDJSON) |

</details>

<details>
<summary><b>Zero-DOM Graph Engine, Fredkin Tape, WH-D CSA64 &amp; SV-GJK++ (graph_bench, AVX-512)</b></summary>

| Workload (`graph_bench`, `bpath-simd v0.3.0`, `kernel: avx512`) | Latency / Throughput | Notes |
| :--- | ---: | :--- |
| Zero-DOM Venturi -> `CsrGraph` (`50,176` nodes, `199,808` CSR arcs) | **`4.48–4.81 ms`** (**`565–608 MB/s`**) | Parallel Venturi projection, zero DOM |
| `shortest_path` / `shortest_path_bidirectional` (corner-to-corner) | **`1.266 ms`** / **`1.411 ms`** | Auto-selected exact integer `dial2` / `BiCsrGraph` |
| **`Landmarks(16)` `ALT` / `Bi-ALT`** (`0 -> 50,175`) | **`0.026 ms`** / **`0.033 ms`** | **`48.7x` faster** than Dijkstra (parallel symmetric build **`17.19–25.80 ms`**, `-50%` RAM) |
| **`CompactGraph`** (`f32` 8 B/arc, **`1.72 MiB` vs `3.24 MiB` CSR**) | **`1.038 ms`** `sssp` / **`2.320 ms`** `sp` | **`-46.9%` graph RAM** via 8 B/arc `f32` CSR |
| Turn Penalties (`TurnTable`) / Time-Dependent (`PiecewiseLinearProfile`) | **`12.256 ms`** / **`5.378 ms`** | Edge-expanded turns (`cost=12758`) & FIFO piece-wise linear |
| `k_nearest (k=500)` / `driving_distance (budget=800, 983 nodes)` | **`0.010 ms`** / **`0.023 ms`** | Generation-stamped sparse TLS `Workspace` |
| `voronoi` / `voronoi_into` (`64` seeds, full 50k graph) | **`1.396 ms`** / **`1.191 ms`** | SoA `Dial2` AVX-512 multi-source partitioning |
| `od_cost_matrix_par` (`64x64 = 4,096` pairs, `budget=4000`) | **`9.44 ms`** | Lock-free multi-core `WorkerPool` fan-out (`1536` reachable) |
| GeoJSON `FeatureCollection` (`10k` nodes, `39.6k` arcs, `HaversineMetersInt`) | **`2.26–2.53 ms`** ingest / **`0.182 ms`** route | Flat `CoordIndex` + cached `cos(lat)`; `geo_astar` `0.782 ms` (`21,087 m`, `199` hops) |
| **Dynamic $O(1)$ Closure + `Bi-ALT`** (`close_undirected_edge` + route) | **`0.030–0.048 ms/step`** (**`841–1,112x`** vs rebuild) | **`0 ns` CSR & `Landmarks` rebuild** vs `25.22–53.89 ms` full rebuild |
| **Venturi `CSA64` Quorum Sieve** (`262k` rows × `16` preds, `>= 10`) | **`0.040 ms`** (**`58.7x`** vs `2.352 ms` scalar) | 64-lane vertical Carry-Save Adder + L1 256-word tiling |
| **Fredkin `BitmaskPredicateTape`** (`262k` rows, `8` vars, `6` ops) | **`0.039 ms`** (**`6.72G rows/s`**) | Hash-consed `IteDag` + Kleene dual-rail `(may_true, may_false)` + `PROVEN UNSAT` |
| **Bonsai-2 `WH-D` `Soft-L1 CSA64`** (`16k × 16-D`, `60x` outlier) | **`0.051 ms`** (**`3.2x`** vs `0.164 ms` brute-force) | Crest `12.9 -> 1.0`; prunes **`99.68%`** (`53/16,384` exact evals, `0` false negatives) |
| **GeoJSON `SV-GJK++` `48 B` `DSS`** (`10k` nodes vs convex polygon) | **`0.142 ms`** (**`14.2 ns/node`**) | **`9,898/9,900` (`99.98%`)** exterior nodes exit in `O(1)` 1-probe `DSS` |
| **`Occ3` 2-Core Peel / `pseudotime` (`16` wp `f32`) / `3-Switch` OT (`8` shards)** | **`4.24 ms`** / **`30.21 ms`** / **`101.88 ms`** | `50,176`-node grid (`20` pseudotime iters; `250` `2-switch` + `6` Kempe `3-switch`) |
| **`solve_batch` (`16×50k`) / `knn_csr` (`128×16`) / `SignedJsonGraph` (`5k`)** | **`2.79 ms`** / **`0.30 ms`** / **`0.37 ms`** build | Zero-alloc `WorkerPool` batch SSSP, $k$-NN CSR & SPFA+Johnson (`sp` `0.203 ms`) |
| `PackBuilder::add_ndjson_auto_clustered` (`40k` docs, zero `route_key`) | **`0.050 ms`** query (**`3.1x`** vs unclustered `0.153 ms`) | Build **`16.06 ms`** (`AVX-512BW` Gray64 + LSD radix + 4-slot `VPOPCNTDQ` ring); prunes **`54/77`** blocks |

</details>

## Install

100% zero third-party dependencies across **all** feature combinations (`tanukijson`, `bpath`, and `bpath-simd` are all first-party crates under AGPL-3.0 or Commercial):

```toml
# Default (std, dom, query, tesla, venturi, graph-simd -> bpath-simd v0.3.0 + built-in codec)
tanukijson = "0.10.0"

# Minimal 0-crate #![no_std] + alloc core (tape, ondemand, minify, writer, jsonc, codec, bitmask_tape, geo_exact)
tanukijson = { version = "0.10.0", default-features = false }

# Portable AVX2-free graph engine (bpath v0.3.0 instead of bpath-simd v0.3.0)
tanukijson = { version = "0.10.0", default-features = false, features = ["graph"] }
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

// 4. Zero-dependency typed structs (zero-copy &str + 0 proc-macros)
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

<details>
<summary><b>More examples: JsonWriter, JSONC surgical edits &amp; Reproduce Benchmarks Locally</b></summary>

```rust
// Build JSON output without a DOM
use tanukijson::JsonWriter;
let out = JsonWriter::build(|w| {
    w.object(|w| {
        w.field_u64("id", 42);
        w.field_str("name", "ada");
    });
});
assert_eq!(out, r#"{"id":42,"name":"ada"}"#);

// Strip JSONC comments, then patch a field while keeping them
use tanukijson::jsonc::{set_jsonc_field, strip_jsonc};
let jsonc = r#"{ "id": 42, // note
  "name": "ada" }"#;
let plain = strip_jsonc(jsonc).unwrap();
assert_eq!(tanukijson::parse_tape(&plain).unwrap().at_pointer("/name").unwrap().as_str(), Some("ada"));
assert!(set_jsonc_field(jsonc, "id", "43").unwrap().contains("// note"));
```

Run the self-contained benchmark harness against upstream `simdjson` and `simdjson-data` on your own CPU (`C++20 -O3 -march=native` unity build vs `RUSTFLAGS="-C target-cpu=native"`):

```bash
# Linux / macOS
./scripts/bench-vs-simdjson.sh
```

```powershell
# Windows
.\scripts\bench-vs-simdjson-windows.ps1
```

</details>

## Documentation

- [Architecture & Modules](docs/architecture.md) — Stage 1/Stage 2 layout, feature matrix, and local check commands
- [Tesla Valve Guide](docs/tesla-valve.md) — Diodic NDJSON masks, `.tvj` pack indexing, and when to use each layer
- [Venturi Architecture Guide](docs/venturi.md) — Vertical SoA projection, shredded `.tvs` stripes, Zone Maps, and Lazy Cracking
- [Benchmarks & Comparisons](docs/benchmarks.md) — Apples-to-apples `simdjson` comparison, `codec_bench`, `json_bench`, `tesla_bench`, `venturi_bench`, `graph_bench`, and methodology
- [Changelog](CHANGELOG.md) — Release history through `0.10.0`
- [API Reference](https://docs.rs/tanukijson) — Complete crate docs on `docs.rs`

## License

Copyright 2026 Dan Alec. Dual-licensed under **GNU AGPL-3.0-only** ([`LICENSE`](LICENSE)) for open-source use, or a **commercial license** ([`LICENSE-COMMERCIAL.md`](LICENSE-COMMERCIAL.md)) for closed-source / proprietary / SaaS deployments (contact `danalec@gmail.com`). See [COPYING](COPYING) and [NOTICE](NOTICE).

## Star history

<a href="https://star-history.com/#danalec/tanukijson&Date">
<picture>
<source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=danalec/tanukijson&type=Date&theme=dark">
<source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=danalec/tanukijson&type=Date">
<img alt="Star History Chart" src="https://api.star-history.com/svg?repos=danalec/tanukijson&type=Date&theme=dark">
</picture>
</a>
