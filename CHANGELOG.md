# Changelog

All notable changes to `tanukijson` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.8.0] - 2026-12-19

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

## [0.7.0] - 2026-12-19

### Breaking Changes

- **100% Zero Third-Party Crates across all feature combinations (`--no-default-features`, `default`, `--all-features`)**: Removed the optional `serde` feature, `tanukijson::serde` module (`src/serde_bridge.rs`), and `SerdeError`, eliminating all 7 external third-party packages (`serde`, `serde_core`, `serde_derive`, `syn`, `quote`, `proc-macro2`, `unicode-ident`) from `Cargo.toml` and `Cargo.lock`. Replaced with the built-in zero-dependency `tanukijson::codec` module and `derive_json!` macro.
- **Default features include `graph-simd` (`bpath-simd v0.2.1`)**: `default = ["std", "dom", "query", "tesla", "venturi", "graph-simd"]` ships the auto-detecting SIMD graph engine out of the box while remaining 100% first-party (`tanukijson` + `bpath-simd`). Disable default features (`default-features = false`) for the 0-crate `#![no_std] + alloc` core, or use `--no-default-features --features graph` for portable AVX2-free `bpath v0.2.1`.

### Added

- **Built-in Ultra-Fast Zero-Dependency Typed Codec (`tanukijson::codec` + `derive_json!`, `src/codec.rs`, `examples/codec_bench.rs`)**:
  - Always available in both `#![no_std] + alloc` and `std` with zero external crates and zero proc-macros (`macro_rules!`).
  - Core traits and types: `JsonSerialize`, `JsonDeserialize<'de>`, `JsonMapKey<'de>`, `JsonMapKeyEncode`, `MapKeyStr`, `CodecWriter<'a, const PRETTY: bool>`, `CodecReader`, `CodecError`, `IgnoredAny`, and `RawJson<'a>`, with built-in implementations for all primitives (`u8..=u128`, `i8..=i128`, `usize`/`isize`, `f32`/`f64`, `bool`, `char`, `()`), zero-copy `&'de str`, `Cow<'de, str>`, `String`, `Option<T>`, `Box<T>`, `Rc<T>`, `Arc<T>`, `[T; N]`, `&[T]`, `Vec<T>`, tuples up to 12 elements, `BTreeMap`, `BTreeSet`, `HashMap`, `HashSet`, `RawValue`, and `Number`.
  - Single-document, JSONC, streaming, and multi-core `WorkerPool` NDJSON APIs: `from_str`, `from_slice` (fused Stage-1 Keiser-Lemire SIMD UTF-8), `from_jsonc_str`, `from_jsonc_slice`, `to_string`, `to_string_pretty`, `to_vec`, `to_vec_into`, `to_vec_pretty`, `to_vec_pretty_into`, `to_writer`, `to_writer_pretty`, `for_each_ndjson`, `for_each_ndjson_str`, `decode_ndjson`, `decode_ndjson_par`, `encode_ndjson`, `encode_ndjson_into`, and `encode_ndjson_par`.
- **`bpath-simd v0.2.1` / `bpath v0.2.1` Graph Engine Upgrade (`src/graph.rs`, `examples/graph_bench.rs`)**:
  - Includes the upstream `v0.2.1` `Workspace` / `CompactWorkspace` `next_gen` stamp-reset fix for safe TLS workspace reuse across growing graphs without re-allocation.
  - Single-pass UTF-8 `&[u8]` graph builders (`from_ndjson_edges_bytes`, `from_ndjson_u32_edges_bytes`, `from_geojson_linestrings_bytes`), zero-alloc SoA `voronoi_into` / `voronoi_partitions` / `sssp_into` / `nearest_seed` / `multi_target_costs`, and GeoJSON spatial lookup (`node_at_coord`, `shortest_path_coords`).
  - Bidirectional CSR & Landmarks (`BiCsrGraph`, `shortest_path_bidirectional`, `Landmarks`, `build_landmarks`, `shortest_path_alt`, `shortest_path_bidirectional_alt` in **`0.035 ms/query`**).
  - 8 B/arc `f32` `CompactGraph` (`-46.9%` graph RAM vs `f64` CSR: `shortest_path_compact`, `driving_distance_compact`, `voronoi_compact`, `sssp_compact`, `sssp_compact_into`).
  - Automatic provably admissible GeoJSON A\* (`shortest_path_geo_astar`, `shortest_path_coords_astar`, `shortest_path_astar`), edge-expanded turn penalties (`TurnRule`, `TurnTable`, `shortest_path_with_turns`), and FIFO piece-wise linear time-dependent routing (`PiecewiseLinearProfile`, `shortest_path_time_dependent`, `solve_time_dependent_into`).
- **Adaptive Tesla-Venturi-JSONC Router & Rule 0 `AutoFormat` (`src/venturi/adaptive.rs`, `src/jsonc.rs`)**:
  - `AdaptiveQuery`, `AdaptiveStats`, and `EngineRoute` combining Rule 0 `AutoFormat` JSON/JSONC auto-detection (`has_leading_jsonc`, `is_jsonc_candidate`, `parse_tape_auto_in_place`, `parse_flat_auto`, `parse_flat_auto_bytes_into`, `parse_auto`, `parse_auto_bytes`), topology routing (`StreamVault` for root arrays / pretty-printed JSON), and 64-line L1 pilot selectivity calibration between `TeslaDiode` and `VenturiLaminar`.
  - Single-pass UTF-8 `&[u8]` streaming & projection entry points (`project_ndjson_bytes`, `project_ndjson_par_bytes`, `project_ndjson_with_config_bytes`, `for_each_ndjson_tape_batch_bytes`, `for_each_ndjson_lazy_batch_bytes`, `for_each_ndjson_token_batch_bytes`).
- **CI Zero-Third-Party-Crate Guard (`.github/workflows/ci.yml`)**: automated check enforcing that only first-party packages (`tanukijson`, `tanuki_ref`, `bpath`, `bpath-simd`) exist in `Cargo.toml` and all `Cargo.lock` files.

### Performance

- **Speculative 1-instruction struct key matching & compile-time pre-quoted headers (`codec`, `token_ondemand`, `serialize`)**: on bare-metal `CachyOS` (`AMD Ryzen 7 255`, AVX-512, `threads=10`), `codec_bench` reaches **`37.2 ns/doc` (`4.44 GB/s`)** single-struct encode, **`90.3 ns/doc` (`1.83 GB/s`)** zero-copy decode, **`4.86 ms` (`6.18 GB/s`, `41.2 M rows/s`)** `decode_ndjson_par`, and **`4.52 ms` (`6.64 GB/s`, `44.3 M rows/s`)** `encode_ndjson_par`.
- **Codebase-wide `bpath-rs v0.2.0` microarchitectural replications**:
  - `bpath_prim`: `fast_push`, `vec_reserve_cold`, `fast_extend_bytes`, stack `SmallBuf<T, N>`, and `f32`/`f64` radix-order bijections.
  - `dtoa`, `serialize`, `writer`: 2-way software-pipelined `write_f64_pair_ptr`, batched raw-pointer numeric array loops, `< 16 B` SWAR bypass avoiding per-key `vzeroupper`, and single whole-pass `#[target_feature]` regions (`Compact Serialize` 14-corpus geomean **`3.30 GB/s`** vs `simdjson` `1.93 GB/s` = **`1.71x`**).
  - `jsonc`, `intern`, `value`, `tape`, `index_parser`, `token_ondemand`, `ondemand`, `query`, `pool`: whole-pass `avx2,bmi1,bmi2,lzcnt,popcnt` `strip_jsonc_avx2`, 8-byte aligned `Slot` + whole-pass `aes,bmi2` DOM construction, reusable TLS scratch & lazy `string_buf`, `SmallBuf<PathSelector, 4>`, and 64-byte `CachePaddedCell` per-worker state in `WorkerPool` (`Stage 1` `&[u8]` **`14.25 GB/s`** vs `simdjson` `13.51 GB/s`, `top_tweet` **`9.56 GB/s`**, `partial_tweets` **`9.18 GB/s`**, `at_pointer` `twitter` **`12.17` / `13.18 GB/s`**).
  - `venturi` & `tesla` & `graph`: in-place 2-way branchless `filter_active` in `tesla::ngram` (zero second `Vec` allocation), fused UTF-8 `ColumnBatchStreamIter`, `SmallBuf<DictL1Slot, 8>`, pre-counted BMI2 `collect_64_simd`, dual-accumulator AVX2 masked sums, stack 256-bit `DictStr` bitsets, and `#[cold]` stripe promotion paths (`VenturiStore` ingest **`10.80 ms` / `3.62 GB/s`**, Tier 2 selective **`2,612.43 GB/s`**, `Tesla Streaming 10T` **`72.52 GB/s`**, `NibblePrefilter` **`37.86 GB/s`**, `CsrGraph` ingest **`4.70 ms` / `579.04 MB/s`**, `Bi-ALT` **`0.035 ms/query`**).

## [0.6.0] - 2026-12-18

### Added

- **Fused Keiser-Lemire SIMD UTF-8 validation (`src/utf8.rs`)**: `validate_utf8`, `validate_utf8_str`, fused directly into Stage 1 (`json_scan`), `minify_bytes_checked` / `minify_bytes_checked_into`, `parse_tape_bytes_into`, `parse_flat_bytes_into`, `TokenOndemand::{from_bytes, with_bytes_scratch}`, and `LazyOndemand::{from_bytes, from_bytes_scratch}` (`AVX-512BW` / `AVX2` / `NEON` / 64-bit SWAR).
- **`#![no_std] + alloc` core**: `default-features = false` compiles cleanly on bare-metal targets (`x86_64-unknown-none`, `aarch64-unknown-none`, `wasm32-unknown-unknown`) with optional `dom`, `query`, and `serde` features (`src/detect.rs` uses pure `core` CPUID + `OSXSAVE`/`_xgetbv(0)`).
- **Zero-DOM Streaming `JsonWriter` & `JsonIoWriter` (`src/writer.rs`)**: compact and pretty streaming writer (`JsonWriter`, `NonFiniteFloatError`, `finish_line()` for NDJSON, `value_tape()`) reusing SIMD string escaping, `DIGITS2`/`to_bcd8`, and shortest-roundtrip `f64` (`src/dtoa.rs`), plus 64 KiB auto-flushing `#[cfg(feature = "std")] JsonIoWriter`.
- **Opt-in SIMD JSONC, Surgical Editing & RFC 7396 JSON Merge Patch (`src/jsonc.rs`)**: `strip_jsonc`, `strip_jsonc_in_place`, `strip_jsonc_str_in_place`, `strip_jsonc_into`, `parse_tape_jsonc_in_place`, `parse_jsonc`, `set_jsonc_field`, `remove_jsonc_field`, `merge_patch_json`, `merge_patch_jsonc_preserving`, and `#[cfg(feature = "dom")] merge_patch_arena`.
- **Optional Zero-Copy `serde` Bridge (`features = ["serde"]`, `src/serde_bridge.rs`)**: `tanukijson::serde::{from_str, from_slice, from_jsonc_str, to_string, to_string_pretty, to_vec, to_vec_pretty, to_writer, to_writer_pretty}` + `SerdeError`, compatible with both `std` and `no_std + alloc` while keeping default features 100% zero external dependencies.
- **Zero-DOM Streaming JSONPath (`src/query.rs`)**: `CompiledJsonPath::{for_each_ondemand, for_each_ondemand_bytes, query_ondemand_raw, query_ondemand_bytes_raw}` evaluating all JSONPath selectors (`Field`, negative/positive `Index` and `Slice`, `Wildcard`, `Union`, `Recursive*`) directly over `TokenOndemand` without building a `Tape` or `Arena`, plus `TokenValue::raw_slice`.

### Changed

- Updated `.github/workflows/ci.yml` to verify `--features serde` (`no_std` and `std`) and cross-target `x86_64-unknown-none` & `aarch64-unknown-none` `clippy` gates.

### Performance

- Fused AVX-512BW Keiser-Lemire UTF-8 validation (`128B` inline `check_pair` + scalar `feed_ascii()`) eliminates the second scalar pass on `&[u8]`: on `CachyOS` (`AMD Ryzen 7 255`, AVX-512, `threads=10`, `HEAD 0978288`) the 14-corpus `&[u8]` Stage-1 geomean reaches `14.27 GB/s` (`&str` `15.46 GB/s`) vs `simdjson` `13.25 GB/s`, `Tape` `2.97 GB/s` (`&str` `3.05 GB/s`) vs `2.66` padded / `2.23` unpadded, `minify_bytes_checked` `26.09 GB/s` (`min_str` `29.07 GB/s` vs `simdjson` `26.46 GB/s`), and compact Serialize `3.28 GB/s` vs `1.74 GB/s` (wins `13/14` corpora). On-demand queries lead on JSON Pointer `twitter` (`1.41x` `&[u8]` / `1.52x` `&str` via `LazyOndemand`) and `canada_coords` (`1.14x` / `1.15x` via `for_each_f64_pair`), while `simdjson` remains faster on `top_tweet`, `find_tweet`, `partial_tweets`, and `distinct_user_id` (`&[u8]`).
- Stage 2 `numparse` (`0.<19 digits>` significant-digit tracking stays on inline `eisel_lemire_short_frac`) and `tape` 64-bit token-pair lookahead in numeric array loops.

## [0.5.2] - 2026-12-18

### Added

- `ArrayCursor::skip_next` and `ArrayCursor::next_str_in` on `TokenOndemand` for zero-decode element skipping and caller-buffered unescaped string extraction during sequential array streaming.

### Performance

- **Tesla (`NibblePrefilter` & streaming)**: Outlined `find_avx512_alignr` and `find_avx2_alignr` (`#[inline(never)]`) to eliminate 28 KiB L1I bloat in `find_avx512`, converted `find_avx512_alignr` to a branchless dual-mask `vpcmpeqb` loop, replaced `memcmp` calls in `NibblePrefilter::confirm_at` with pure-register unaligned `u64`/byte loads (avoiding Win64 `VZEROUPPER` + 32-`ZMM` stack spills every 64 B), and switched `scan_ndjson_slice` / `scan_ndjson_mask_slice` to `pool::with_tls_scratch` (`nib_1t`: **`45.90 GB/s`**, `tesla_bench` `1T NibblePrefilter`: **`48.24 GB/s`** — `1.95×` over `v0.4.0`).
- **Venturi (`Projector` Tier 1)**: Extended hoisted `project_ndjson_1col_typed` to strict RFC 8259 last-key-wins mode (`!early_exit`), packed `PredField` to 24 bytes with 2-word `u64` register key matching (`pack_key16` for keys `<= 16 B`), and passed depth by value in `skip_to_close_deep_ptr` (`venturi_bench [E2]` `100% SUM`: **`16.44 ms` / `2.82 GB/s`**, `1.82×` vs `Tape`, `-28.6%` vs `v0.4.0`).
- **Benchmarks & NDJSON harness (`tanuki_ref`)**: Updated `amazon_cellphones_100x` to use `FnvHasher`, `ArrayCursor::{skip_next, next_str_in}`, and `4×` work-stealing chunks (**`5.47 GB/s` `1T` / `49.44 GB/s` `32T`**, `1.25×` over `simdjson` on both `1T` and `32T`), and refreshed `README.md` and `docs/benchmarks.md` with verified native AMD Ryzen 9 7950X3D numbers (`Tesla-Venturi Hybrid`: **`1,644.03 GB/s`**, `Venturi Tier 2`: **`2,402.07 GB/s`**).

## [0.5.1] - 2026-12-18

### Changed

- Replaced optional `graph-avx2` (`bpath-avx2`) and `graph-avx512` (`bpath-avx512`) features/dependencies with `graph-simd` powered by **`bpath-simd`** (single adaptive runtime SIMD auto-detecting crate: `AVX-512` -> `AVX2` -> `SSE2`/`NEON` -> `SWAR`), alongside portable `graph` (`bpath`). Default features remain 100% zero external dependencies.
- Added `tanukijson::graph::detected_kernel_name()` and re-exported `Kernel` / `detected_kernel` under `graph-simd`.
- Updated `README.md`, `docs/benchmarks.md`, `scripts/bench-windows.ps1`, and `scripts/bench-vs-simdjson-windows.ps1` with native AMD Ryzen 9 7950X3D `v0.5.x` benchmarks (including `graph_bench` with `bpath-simd`).

### Performance

- Added key+value spread penalty in `NibblePrefilter::new` so `"key":"value"` needles span both halves inside the 15-byte `vpalignr` window (`1T NibblePrefilter` in `tesla_bench`: `31.27 GB/s`).
- Outlined the 4-way MLP deep-skip helper (`skip_to_close_deep_ptr`) so shallow depth 1–3 skips in `TokenOndemand` pay zero extra branch overhead.

## [0.5.0] - 2026-12-18

### Added

- **Optional `tanukijson::graph` module** powered by `bpath` (default features remain 100% zero external dependencies):
  - Zero-DOM graph builders: `JsonGraph::from_ndjson_edges`, parallel `JsonGraph::from_ndjson_u32_edges`, `JsonGraph::from_venturi_store`, and `JsonGraph::from_geojson_linestrings` (`GeoMetric::{Euclidean, HaversineMeters, HaversineMetersInt}`) streaming via `TokenOndemand::for_each_f64_pair`.
  - Thread-local generation-stamped `Workspace` queries: `shortest_path`, `shortest_path_by_name`, `driving_distance`, `k_nearest`, weighted `voronoi` (supporting signed `seed_potentials`), `sssp`, `query_sparse_with`, and multi-core `od_cost_matrix_par`.
  - `PackBuilder::add_ndjson_auto_clustered`: automatic signature-coherent `.tvj` block clustering without a manual `route_key`, using `bpath::voronoi` over a sparse `JsonSig512` Hamming-distance graph (integer `Dial2` fast path).
- **Venturi Top-K queries**: `top_k_u64`, `top_k_i64`, and `top_k_f64` on `ColumnBatch`, `VenturiQuery`, and `LazyVenturiQuery`, backed by an SoA 4-ary `Heap4`, order-preserving IEEE-754/signed key bijections, and best-bound-first `ZoneMap` stripe pruning.
- **Exact I/O extent coalescing**: `PackPlan::build_with_gap` and `cut_units_with_gap` powered by exact linear DAG dynamic programming calibrated per backend (`InMemory`, `Mmap`, `DiskFile`).

### Fixed

- `ColumnBatch::filter_f64_with` and sparse numeric evaluation now handle `F64Gt`/`F64Lt` predicates over integer-shredded (`I64`/`U64`) columns instead of returning empty.
- `ZoneMap::may_satisfy_f64_{gt,lt}` correctly guards `has_nan` metadata.
- `VenturiStore::crack_columns` safely skips `raw_len == 0` stripes created by `seal_hot_tail`.
- `SlimBitmasks::span_may_have_backslash` consults `bs_block_bits` for strings `> 128 B` instead of conservatively returning `true`.
- Deterministic `obj_bloom` in `tape_to_flat_seeded` avoids mod-64 collisions on objects with `> 32` keys.

### Performance

- **Core primitives (`bpath_prim`)**: O(1) generation-stamped object-key deduplication (`GenStamp`/`GenPosTable`) in `tape` and `index_parser`, monotonic key-order detection in `Arena::push_object_staged`, `ParserScratch::for_tokens` avoiding 5 unused `Vec<u64>` allocations, O(N) `TapeValue::push_array_slice`, 4-way software-pipelined MLP `skip_to_close_ptr` in `TokenOndemand`, and O(1) intrusive doubly-linked LRU in `BoundedFilePool`.
- **Tesla**: flat 64-bit `SwarBucketArena` in `PackBuilder::add_ndjson_clustered` (-17.5% build time on 400k docs), exact all-pairs joint-cost selection in `NibblePrefilter::new` (with `vpalignr` adjacency discount), and Smith's-rule predicate ordering in `AndMask::from_masks`.
- **Venturi**: exact argmin-bytes numeric codec selector with null-slot normalization, signed `I64` wrapping FOR (for zero-crossing ranges), and bit-exact `F64` RLE; density-based `max_columns` shredding eviction; O(N + E) `SwarBucketArena` residual grouping; 4-way replicated stack histograms in `accumulate_dict_codes`; 4-accumulator AVX2 `simd_sum` with masked partial-word vectorization; `DictGroupAcc` wired into `QueryAcc`; zero-copy `RawContains -> DictStr` lowering; selectivity guard on fused 1-bit sparse eval; and parallel `project_stream_par` on clean NDJSON `>= 256 KiB`.

## [0.4.0] - 2026-12-14

### Breaking Changes

- `ZoneMap::F64.sum_hint` changed from `f64` to `Option<f64>` so legacy v1 (`TNKVC001`) footers without float sum hints safely fall back instead of misreporting `0.0`.
- `CompiledJsonPath::parse` strictly enforces RFC 9535 integer grammar and I-JSON safe integer bounds (`-(2^53 - 1)..=(2^53 - 1)`), quote-specific escapes, unescaped control-character rejection (`< 0x20`), and recursive query depth/result caps (`MAX_QUERY_RESULTS = 1_000_000`, recursion depth `< 128`).
- `ArrayCursor::{next_u64, next_i64}` return `Err` and close the cursor on type mismatch or integer overflow instead of returning `Ok(None)`.

### Added

- `parallel_stream_file_mmap` (`unsafe fn`) for callers that opt into Unix `mmap(2)` parallel file streaming with immutable-file guarantees.
- `PackHeader::write_to` for in-place 32-byte `.tvj` header serialization.
- `JSON_PREFILTER_RANK` table in `tesla::prefilter` prioritizing rare content bytes over JSON syntax/whitespace without altering `.tvm`/`.tvs` n-gram hashes.
- Debug `cargo test --all-features --lib` and `i686-unknown-linux-gnu` `clippy` gates in `.github/workflows/ci.yml`, plus `CARGO_REGISTRY_TOKEN` validation in `.github/workflows/release.yml`.

### Fixed

- Memory safety, concurrency, and ISA gating across `pool`, `serialize`, `minify`, `tape`, `value`, `index_parser`, `token_ondemand`, `json_scan`, `tesla`, `venturi`, `intern`, `detect`, `byte_scan`, and `mmap` (eliminating `reserve_len_uninit`, `Vec<T>`/`Vec<u64>` transmutes, overlapping `copy_nonoverlapping`, Stacked Borrows aliasing in `TokenValue`, pool epoch races, 32-bit `mmap64`, and missing CPU feature gates).
- Hardened Venturi/Tesla v1/v2 stripe, residual, dictionary, validity, and catalog bounds checks (`MAX_STRIPE_ROWS`), converted recursive batch iteration in `ColumnBatchStreamIter::next_batch` into a loop, and made `parallel_stream_file` read safely via `std::fs::read`.

### Performance

- **Number parsing & tape**: Aqrit 2-parallel-mul SWAR in `parse_eight_digits_swar_u64`, pure-GPR `eisel_lemire_short_frac` without Clinger/XMM divergence, 1–4-digit scalar integer peel in `parse_number_ptr_sink`, cold extraction in `ArrayCursor::for_each_f64_pair`, and single bounds check in `parse_tape_core`.
- **Stage 1, On-Demand, Minify & Serialize**: `bs_block_bits` built directly in Pass 1 of `scan_compact_par_min` (dropping temporary `string_backslashes` buffer), branchless `write_idx512_bw`, parallel `scan_step_pair128!`, register-extract `scan_avx2_step!`, `bs_block_bits`-gated key backslash checks, `#[cold]` `TokenValue` panic guard + zero-dependency `skip_to_close_ptr` in `TokenOndemand`, 16-digit `fast_uint_digits`, and AVX-512VBMI2 fast-store bypass + `vpcompressb` minification.
- **Tesla**: `JSON_PREFILTER_RANK`, branchless AVX-512 `JsonMask` probe with lazy newline masks and overlapping `limit - 64` `FIND_FIRST` tail, single-vector head check in `memchr`/`memrchr`, 64-byte chunked LUT windows (`[u64; 67]` / `[u32; 67]`) in `build_sig512_avx512dq`/`avx2`, zero-copy in-place `PackBuilder::flush_pack`, deterministic parallel `PackBuilder::add_ndjson`, and lazy ASCII validation in `execute_plan`.
- **Venturi**: Cross-signedness fused 1-bit sparse filter evaluation (`I64*` over `U64` and `U64*` over `I64`), parallel Stage 1 (`>= 4 MiB`) in `LazyOndemand::from_scratch` + `depth == 1 && c_cnt == 1` close fast-path, `PredField::SlotInline`, hoisted 1-col `ColKind` specialization with register-cached validity, direct code-indexed `group_count_dict`/`group_sum_i64_dict`, stack open-addressed `try_encode_int_dict`, saturated-bloom early exit, fast byte-aligned `unpack_bits`, `Arc`-backed `ColCache`, single-batch `crack_columns`, and AVX-512 dense-word `simd_sum`/`simd_minmax`.

### Changed (Internal)

- Consolidated duplicated `trim_ndjson_line`, `is_safe_archive_filename`, and `ByteCursor` helpers in `src/byte_scan.rs`, and fixed intra-doc link warnings in `src/stream.rs`.

## [0.3.1] - 2026-12-12

- Published v0.3.1 release with initial crate polish and CI adjustments.

## [0.3.0] - 2026-12-12

- Baseline release introducing Stage 1 `SlimBitmasks`, `TokenOndemand`, `Tesla` valve prefiltering, and `Venturi` columnar engine.
