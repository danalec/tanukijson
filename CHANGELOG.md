# Changelog

All notable changes to `tanukijson` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
