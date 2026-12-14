# Changelog

All notable changes to `tanukijson` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
