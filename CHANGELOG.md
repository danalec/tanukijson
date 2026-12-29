# Changelog

All notable changes to `tanukijson` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.10.0] - 2026-12-29

### Added

- **Single-Pass ARM64 NEON & WebAssembly `simd128` Kernels (`src/utf8.rs`, `src/json_scan/simd.rs`, `src/minify.rs`, `src/jsonc.rs`)**:
  - Added Keiser-Lemire 1-pass SIMD UTF-8 validation, Stage-1 structural tokenization, SIMD minification, and offset-preserving JSONC comment/trailing-comma stripping + `is_jsonc_candidate` for both `aarch64` NEON and `wasm32 +simd128` (including full `--all-features` compilation and Node.js runtime execution without WASI).
- **Zero-Dependency Typed Codec Upgrades (`src/codec.rs`, `#![no_std] + alloc` & `std`)**:
  - Extended `derive_json!` and `tanukijson::codec` with newtypes, tuple structs, generic bounds, unit/externally/internally-tagged enums (`#[json(tag = "...")]`), `#[json(rename, alias, default, skip_serializing_if_none, skip)]`, 64 KiB `O(1)` streaming `from_reader` / `to_writer` / `for_each_ndjson_reader` / `encode_ndjson_to_writer`, `NonZero*` / `Duration` / `FlatArena` / `Tape` / `Arena` bridges, and exact `line`/`col`/`path` diagnostics.
- **`#![no_std]` Fredkin `BitmaskPredicateTape`, 3-Valued Kleene Dual-Rail Pruning & `PROVEN UNSAT` / CEC (`src/bitmask_tape.rs`, `src/venturi/{batch,stripe}.rs`, `src/tesla/store.rs`)**:
  - Added hash-consed `IteDag` -> branchless `Op::{And, Xor, Mux}` compiler with free output-polarity inversion (`Val { reg, neg }`) and reverse dead-code elimination, evaluating 512 rows/step (`0.039 ms` / `6.72G rows/s` on `262,144` rows via `SelectionMask::eval_predicate_tape`).
  - Added 3-valued Kleene dual-rail propagation (`KleeneBool`, `KleeneMask64`, `StripeCatalog::eval_zone_map_kleene_tape`, `PackStore::{query_predicate_tape, block_query_predicate_tape}`) eliminating false negatives under arbitrary nested `NOT` / `XOR` / `ITE` on boundary-straddling stripes, plus `< 200 ns` `is_unsatisfiable`, `is_unsat_with_constraints`, and `is_equivalent` short-circuiting.
- **Bonsai-2 Dual-Envelope Walsh–Hadamard + Sign-Flip (`WH-D`) `Soft-L1 CSA64` Vector Search (`src/venturi/wh_csa64.rs`)**:
  - Added dyadic `WH-D` preconditioning (`wh_signflip_fwd_f64`, `wh_signflip_inv_f64`) and `WhSoftL1Index` (`from_rows`, `from_column_batch`, `from_ndjson_vectors`, `query_within_budget`, `query_top_k`) combining exact Parseval-convex dual envelopes with 6-plane vertical `CSA64` bit-plane strikes (`99.68%` candidate pruning and `0` false negatives under `60×` outlier channels).
- **L1 `CSA64` Quorum Sieve, `Occ3Tree` (`33.3 KiB`, `262,144` Slots), `EpochSparseMap` & Online `KantorovichUcb1Router` (`src/bpath_prim.rs`, `src/venturi/{batch,adaptive}.rs`, `src/tesla/store.rs`)**:
  - Added 64-lane vertical Carry-Save Adder (`CSA64`) quorum & violation sieves (`SelectionMask::{quorum_at_least, at_most_violations}` — **`58.7×` faster** than scalar; `PackStore::{query_quorum, block_query_quorum, query_fuzzy, block_query_fuzzy}` with `AVX-512 VPOPCNTDQ` missing-bit counts).
  - Added `#![no_std]` 3-level 64-ary `Occ3Tree` (with zero-`memset` `clear_all_fast`) and generation-stamped `EpochSparseMap`.
  - Added online discounted multi-arm `KantorovichUcb1Router` (`AdaptiveQuery::{new_router, execute_with_router, execute_bytes_with_router}`) adapting dynamically to selectivity regime shifts.
- **`#![no_std]` Exact Geometric Predicates (`StackExpansion`) & `SV-GJK++` (`48 B` `DSS`) GeoJSON Spatial Certifiers (`src/geo_exact.rs`, `src/graph.rs`)**:
  - Added zero-heap 48-limb Shewchuk/Dekker `StackExpansion` (`det2_sign_exact`, `orient2d_sign_exact`, `dot3_sign_exact`, `triple_sign_exact`, `orient3d_sign_exact`, `segments_intersect_exact`, `point_in_polygon_exact`) and `SV-GJK++` with `48 B` `SimplexCache48` 1-probe Directional Support-Separation (`sv_gjk_convex_polygons_2d`, `sv_gjk_polytope_box_certify_3d`, `verify_polytope_box_cert_3d`, `JsonGraph::{nodes_within_polygon_exact, nodes_within_convex_polygon_gjk}` — **`0.142 ms` across `10,000` GeoJSON nodes**, `99.98%` 1-probe exits).
- **Distilled `bpath-rs v0.5.0+` & `bpath-qft` Graph Engines (Waves 1–3, `src/graph*.rs`)**:
  - Parallel symmetric 16-landmark `Landmarks` (`-50%` RAM, **`4.85×` faster** build, `AVX-512F` 8-wide `ALT` **`0.026 ms/query`** & `Bi-ALT` **`0.033 ms/query`**, 64-lane dynamic weight-decrease repair).
  - **$O(1)$ dynamic street closures & live weight mutations with `0 ns` CSR/`Landmarks` rebuild** (`close_arc`, `close_undirected_edge`, `set_arc_weight`, `set_undirected_edge_weight_with_landmarks` — **`0.030–0.048 ms/step`**, **`841–1,112×` faster** than rebuild).
  - `SignedJsonGraph` negative-weight routing (SLF SPFA Bellman-Ford potentials + Johnson reweighting), zero-alloc `WorkerPool` `solve_batch_into` / `solve_batch_compact_into` / `knn_csr`, Theorem-52 `od_rendezvous_sparse` & `od_cost_matrix_rendezvous_into`, 1-pass dual-attribute `from_ndjson_dual_edges*` + adaptive Bi-MitM `shortest_path_rcspp` & `implicit_bidir_rcspp`.
  - Scale-calibrated `tesla_valve_calibrated_graph`, radial `route_tesla_escape` & `diodicity`, `venturi_throat_analyze` / `venturi_throat_join`, `fps_waypoints`, deterministic parallel `brandes_betweenness`, sublinear 64-ary `HorizonVPAWS` capacitated/disjoint multi-flow routing, and algebraic `MicroCDCL` (`3-XOR` Gaussian elimination + `1-UIP`).
  - Single-pass $O(|V|+|E|)$ `Occ3Tree` XOR-leaf 2-core peeling (`peel_leaf_trees`), semi-discrete Wasserstein-1 Optimal Transport (`wasserstein1_ot`), multi-portal Laguerre tessellations (`multi_portal_laguerre`), capacity-balanced `2-switch` / Kempe `3-switch` partitioning (`balanced_partition`), canonical `graph6` codec & bit-parallel `POPCNT` motif auditing (`to_graph6`, `from_graph6`, `audit_motifs_bitparallel`), multi-waypoint geodesic `pseudotime`, and `AVX-512 VPOPCNTDQ` + LSD radix-sorted `PackBuilder::add_ndjson_auto_clustered`.

## [0.9.0] - 2026-12-24

### Licensing

- Dual-licensed under **GNU AGPL-3.0-only** (`AGPL-3.0-only`) and a commercial license (contact `danalec@gmail.com`).

### Added

- **Sound Pre-Rule-0 / Pre-`StreamVault` Tesla Document Rejection & Single-Pass Fused Guard Probe (`src/venturi/adaptive.rs`, `src/tesla/mask.rs`)**:
  - `EngineRoute::TeslaDocReject { predicate_idx }`, `AdaptiveQuery::try_doc_reject`, and `AdaptiveQuery::can_reject_document` reject non-matching monolithic JSON/JSONC documents and root arrays before `is_jsonc_candidate`, `to_vec()`, `strip_jsonc_in_place`, or Stage-1 tokenization while remaining provably sound in the presence of `\` escapes (`\uXXXX`, `\"`) and structural punctuation (`, { } [ ] : " / =`).
  - Public prefilter helpers for downstream consumers (e.g., `rgx`): `is_doc_prefilter_literal`, `DocProbeOutcome`, `JsonMask::is_doc_prefilter_eligible`, `JsonMask::can_reject_document_before_strip`, `JsonMask::probe_doc_reject`, `JsonMask::matches_or_has_byte`, and `AndMask::can_reject_document_before_strip`.
  - Single-pass fused `probe_doc_reject` shares the loaded SIMD vector register between literal matching and the `b'\\'` guard byte on AVX-512BW (4×/2× unrolled) and AVX2.
- **Automatic `pos == 0` → `pos > 0` Switching & Canonical-Order Parallel Line Scanning (`src/tesla/mask.rs`)**:
  - Added `LineMatch`, `DEFAULT_PAR_CHUNK_BYTES` (`256 KiB`), `JsonMask::{for_each_matching_line_with_options, par_for_each_matching_line_with_options, par_for_each_matching_line_chunked}`, and `AndMask::{for_each_matching_line_with_options, par_for_each_matching_line_with_options, par_for_each_matching_line_chunked}`.
  - Zero-newline-cost `pos == 0` jump via `find_first` on misses, switching automatically on the first hit (`pos > 0`) to a fused 4×-unrolled AVX-512BW scan + in-register `\n` popcount loop.
- **Write Clock-Gating (Late Strip) for Line-Oriented JSONC NDJSON (`src/venturi/adaptive.rs`)**:
  - `AdaptiveQuery` detects `/*`-free line-oriented JSONC NDJSON streams where the L1D pilot selects `TeslaDiode`, keeping the input immutable and running `strip_jsonc_in_place` only on L1D `survivors`.

### Performance

- **Shared 2-Load Adjacent-Bigram Kernel for 2–3 Literal Arms (`src/tesla/mask.rs`)**:
  - `SharedBigram23` selects the rarest discriminating adjacent bigram per arm (penalizing shared affixes and JSON keys before `:`) so 2–3 case-sensitive literal arms share only **2 loads per 64 B** (`p` and `p + 1`) on AVX-512BW (2× unrolled, 128 B/iter) and AVX2 (64 B/iter) with exact first-match ordering: **`2.27×–3.51×`** faster on 96 MB `JsonMask::any_literal` (`24.4–26.1 GB/s`), lifting `AdaptiveQuery` single-thread `sparse 0.5%` from `8.14` → **`18.10 GB/s`** (**`2.22×`**), `hybrid 1T` from `7.99` → **`16.59 GB/s`** (**`2.08×`**), and `Tesla Streaming hybrid` to **`28.42 GB/s`** (`1T`) / **`76.45 GB/s`** (`10T`).
- **AVX-512BW (64 B/iter) Tier for JSONC (`src/jsonc.rs`, `#![no_std] + alloc`)**:
  - Added runtime-dispatched `strip_jsonc_avx512` (5-plane `vpshufb` nibble classification + in-register 64 B draining + vectorized `/* */` fills) and branchless `prefix_xor` SIMD `is_jsonc_candidate` (`AVX-512BW` 64 B/iter & `AVX2` 32 B/iter): **`1.88×`** faster `strip_jsonc_in_place` and **`4.61×`** faster `is_jsonc_candidate` on 16 MB JSONC payloads on Zen 4.
- **Adaptive Planner & Compile-Time Polish (`src/venturi/adaptive.rs`, `src/tesla/mask.rs`)**:
  - Single-read `probe_header` (`HeaderFlags`), pre-compiled `pred_masks` / `doc_reject_masks` ROM (zero per-doc heap allocations), fixed 8 KiB L1D pilot window, and plan-width adaptive threshold: **`18.9×–45.0×`** faster on 200×64 KiB monolithic JSON/JSONC (`rare`/`sparse 5%`), **`9.22×`** (`1T`) / **`14.64×`** (`10T`) faster on 64 MB selective JSONC NDJSON, and **`3.70×`** (`51.83 GB/s`) faster on parallel line-numbered rare NDJSON.
  - De-monomorphized `JsonMask::scan_buf` and `AdaptiveQuery::{execute_seq_core, run_seq_route}` to `&mut dyn FnMut`, cutting Thin-LTO (`cgu=1`) downstream build times by ~36% with zero hot-loop overhead.
