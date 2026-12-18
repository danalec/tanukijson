# tanukijson

## Overview
Standalone, zero-dependency `std` SIMD JSON engine extracted from `rgx-core` and accelerated across two parsing stages and horizontal (`tesla`) / vertical (`venturi`) query layers.

Stage 1 (`json_scan`) classifies every 64-byte block into structural/whitespace/quote/backslash/control/container bitmasks and emits a `StructuralIndex` (two `BitSet`s), a fused `CompactIndex` (`scan_compact_into`, light `scan_compact_light_into`, or token-only `scan_tokens_only_into`, with 1-bit-per-64B `bs_block_bits`), a bitmask-only `CompactBitmasks`, or an interleaved `SlimBitmasks` (`BitBlock`, 24B/64B via `scan_slim_bitmasks_into`) using AVX-512 (F/BW/VL/VBMI2 + PCLMULQDQ), AVX2 + PCLMULQDQ, SSE4.2, NEON, WASM `simd128`, or portable SWAR/scalar kernels selected at runtime via `detect` (`std::arch::is_x86_feature_detected!` + `CpuProfile`).

Stage 2 feeds `CompactIndex` / `SlimBitmasks` into complementary consumption models (plus unified `query` RFC 6901 JSON Pointer & RFC 9535 JSONPath navigation):
1. **Indexed DOM (`index_parser`, `value`, `numparse`, `intern`)**: populates a flattened-array `Arena` (`array_elems` + `array_ranges`) with `Value` handles, deduplicated string interning (`Arena::intern_str`, 8-byte `Slot` process-seeded single-probe table with `KnownKey`), single-pass SWAR + Clinger + Eisel-Lemire + `BigInt` fallback number parser (`numparse::parse_number_fast` / `parse_number_ptr_bounded`), and reusable buffers via `ParserScratch` / `parse_with_scratch`.
2. **Flat / Borrowed Tape (`tape`)**: `Tape` (`TapeNode`, `TapeValue`, `Tape::raw_words`, `parse_tape`, `parse_tape_into`, `for_each_ndjson_tape_batch`) builds an 8-byte-per-word borrowed representation directly over the input slice with `mode_loop!` container traversal, numeric-array fast loop, 16 KiB L1D NDJSON window dispatch (`for_each_ndjson_window`), and `bs_block_bits`-gated direct-to-buffer unescaping (plus AVX2 4× `\uXXXX` BMP decoder `try_unescape_4u_avx2` and immediate 3B BMP `u32` stores); `FlatArena` (`FlatValue`, `parse_flat`, `parse_flat_into`) builds a zero-tmp flat SOA owned DOM writing arrays/objects directly into flat storage with process-seeded key hashing (`131_072` cap) and in-place dedup only on repeat keys.
3. **On-Demand (`token_ondemand`, `ondemand`)**: `TokenOndemand` (hoisted token-slice cursor with `ObjectCursor::abandon`/`ArrayCursor::abandon`, `try_find_field`, `for_each_f64_pair`, `at_pointer`, and `for_each_ndjson_token_batch`), `Ondemand` over `CompactIndex` (`from_scratch`/`into_scratch`, iterative `skip_validate()`, length-bitmask + `u64` prefix 1-entry-specialized `KeyChoker`), plus `LazyOndemand` / `LazyValue` over `SlimBitmasks` (`find_field_with`, `for_each_at_path`, 16 KiB BMI2-dispatched `for_each_ndjson_lazy_batch`, 1-block inline `advance_next`, per-64B `bs_block_bits` skip).

Above single-document parsing sits `tesla` (`mask`, `ngram`, `prefilter`, `pack`, `store`), providing nibble-cover `JsonMask` / `AndMask` (`ByteClass`, `compile_nibble_cover`, `decides`, numeric range branches), stack `[u64; 8]` `NGRAM_LUT` 512-bit 4-gram signatures (`JsonSig512`, multi-query hoisted SIMD pruning), `_mm256_testz_si256` rare-pair `NibblePrefilter`, vectorized `memchr_newline` / `memrchr_newline` / `is_pure_ascii_simd`, `.tnkp` v2 (`TNKP0002` / `Manifest`) pack building (`InMemory` / `DiskFile` / `#[cfg(unix)] Mmap`), stack `[Unit; 16]` query planning, unit-level ASCII checks, lazy candidate `ParserScratch`, and parallel NDJSON/pack querying backed by `crate::pool::WorkerPool`.

Alongside `tesla` sits its antithetical vertical engine `venturi` (`plan`, `batch`, `projector`, `stripe`, `store`), providing RFC 6901 + numeric array-index `ProjectionPlan`, 1-col `try_find_field` NDJSON projection, L1/L2-resident `ColumnBatch` SoA with branchless AVX-512/AVX2/portable SIMD predicates and aggregations (`SelectionMask`, `DictGroupAcc`), Stage-1 `SlimBitmasks` Subtree Vaulting and parallel projection (`project_ndjson_par`, `project_stream_par`, `project_document`), v2 shredded `.tvs`/`.tvc` stripes (`FOR`/`DELTA`/`RLE`/`INT_DICT`, O(1) `SparseU64Reader`, fused 1-bit sparse filter eval, opt-in `with_verify_crc`, 512-bit Bloom/`JsonSig512` `ZoneMap`, `_residual`, append-only hot tail), and on-demand Lazy Cracking (`VenturiStore` across `InMemory`, `DiskFile` + `BoundedFilePool`, and `#[cfg(unix)] Mmap`).

The crate uses `std` unconditionally with zero external dependencies and no `serde` feature.

## Interface
- `pub use parser::{parse, to_string, to_string_into, to_string_pretty, to_string_pretty_into}` — `parse(input: &str) -> Result<Arena, JsonParseError>`, fast `Vec<u8>`/string serializers, and `serialize_tape_*` for [`TapeValue::to_json_string`] / [`TapeValue::to_json_into`].
- `pub use minify::{minify, minify_into, minify_bytes_into}` — raw-to-raw SIMD JSON whitespace minifier (AVX-512VBMI2 `VPCOMPRESSB`, AVX2, SSE4.2, NEON, WASM `simd128`, scalar).
- `pub use index_parser::{parse_with_scratch, ParserScratch}` — reusable Stage-1/Stage-2 scratch parser returning `Arena`.
- `pub use intern::KnownKey` — pre-hashed key descriptor for `Arena::object_get_known`.
- `pub use tape::{Tape, TapeNode, TapeValue, TapeArrayIter, TapeObjectIter, for_each_ndjson_tape_batch, parse_tape, parse_tape_into, FlatArena, FlatValue, parse_flat, parse_flat_into}` — 8-byte/word borrowed tape (with `to_json_string`/`to_json_into` and batched NDJSON streaming) and flat SOA owned DOM parsers.
- `pub use query::{QueryError, CompiledJsonPath, PathSegment, PathSelector, json_path_to_pointer}` — RFC 6901 JSON Pointer & RFC 9535 JSONPath across all models.
- `pub use value::{escape_json_string, write_escaped, Arena, Number, Value}` — handles (`Value`, `Number`), `Arena` (`with_capacity`, `intern`, `intern_str`, `object_get`, `object_get_known`, `object_iter`, etc.).
- `pub use ondemand::{Ondemand, Value, LazyOndemand, LazyValue, KeyChoker, for_each_ndjson_lazy_batch}` — cursor parsers (`root_lazy`, `object_entries_choked`, `LazyOndemand`, batched NDJSON streaming) plus [ondemand](./ondemand/EGM.md) differential suite.
- `pub use tesla::{ByteClass, JsonMask, MaskBranch, JsonSig512, NibblePrefilter, ...}` — `mask::{ByteClass, MaskBranch, JsonMask, compile_nibble_cover, extract_u64_after_key}`, `ngram::{build_sig512, build_query512, JsonSig512}`, `prefilter::{NibblePrefilter, memchr_newline, is_pure_ascii_simd}`, `pack::{PackHeader, Manifest, DocLoc, PackRecord, Unit, PackPlan, DEFAULT_BLOCK_BYTES, cut_units, merge_buckets, prune_by_ngram}`, and (`std`) `parallel::{PackBuilder, PackQueryStats, NdjsonUnit, cut_ndjson_units, parallel_ndjson_slice, parallel_ndjson_tape, parallel_ndjson_lazy, parallel_ndjson_mask_slice, parallel_ndjson_mask_count, parallel_ndjson_file, parallel_pack_query, parallel_pack_query_manifest, parallel_pack_block_query}`.
- `pub use venturi::{ColKind, ColSpec, ColumnBatch, ProjectionPlan, SelectionMask, ...}` — `plan::{ColKind, ColSpec, ProjectionPlan, PlanError}`, `batch::{ColumnBatch, ColumnData, SelectionMask, DEFAULT_BATCH_ROWS, group_count_dict, group_sum_i64_dict}`, `projector::{ProjectorConfig, project_ndjson, project_stream, project_document}`, `stripe::{ShreddedStripe, ShredConfig, StripeCatalog, ZoneMap, DEFAULT_STRIPE_ROWS}`, and (`std`) `parallel::{VenturiStore, VenturiQuery, LazyVenturiQuery, VenturiQueryStats, parallel_ndjson_project, set_auto_seal_rows, group_count, group_sum_i64, min_max_i64, min_max_u64, min_max_f64, reconstruct_rows}`.
- `pub use error::{ErrorCategory, JsonError, JsonResult}` — structured diagnostics and byte offsets.
- `pub use raw_value::RawValue` — unvalidated raw JSON fragment wrapper.
- `pub use stream::{ndjson, NdJsonIter, StreamParser}` and (`std`) `from_reader`.
- `json_scan` & `detect`: [json_scan](./json_scan/EGM.md) — Stage 1 (`StructuralIndex`, `CompactIndex`, `CompactBitmasks`, `SlimBitmasks`, `BitBlock`, `scan`, `scan_compact_into`, `scan_compact_light_into`, `scan_tokens_only_into`, `scan_bitmasks_into`, `scan_slim_bitmasks_into`, `has_sse42`, `has_avx2`, `has_avx512_json`, and `detect::bmi2_popcnt` probes).

## Invariants
- A parsed `Value` (arena), `TapeValue` (borrowed tape), or `FlatValue` (flat arena) never owns allocations directly; its parent `Arena`, `Tape`, or `FlatArena` owns the storage.
- `Arena::intern` and `Arena::intern_str` deduplicate distinct strings in a process-seeded open-addressed hash table; `Arena` object key iteration follows interned-index order, while `Tape` preserves source object order and `FlatArena` preserves first-appearance order (with last-wins values on duplicate keys).
- Stage 2 parsers (`index_parser`, `tape`, `ondemand`) navigate using `CompactIndex` token positions and bitmasks without re-scanning source bytes for structural boundaries.
- Lazy skipping in `ondemand` must preserve document validation parity with `Arena` on visited containers; `ondemand/tests.rs` verifies full differential agreement across strict and lazy paths.
- `tesla::ngram` and `tesla::prefilter` guarantee zero false negatives against UTF-8 literal substrings.
- All feature combinations (`--no-default-features`, `dom`, `query`, `tesla`, `venturi`) build with zero external dependencies and pass clippy & tests cleanly.
- CPU feature detection in `detect` caches XCR0/CPUID probes once in atomic/OnceLock globals; `intern` initializes process-wide hash seeds once via `OnceLock`.
- `stream::from_reader`, `tesla::PackBuilder`/`PackStore`, `venturi::VenturiStore`, and `mmap` perform caller-requested file/reader/mmap operations.

## Verification
- Run: `cargo fmt --all -- --check`
- Run: `cargo test --release`
- Run: `cargo test --release --no-default-features --lib`
- Run: `cargo clippy --all-targets -- -D warnings`
- Run: `cargo clippy --no-default-features --lib --target wasm32-unknown-unknown -- -D warnings`
- Run: `RUSTFLAGS="-C target-feature=+simd128" cargo clippy --no-default-features --lib --target wasm32-unknown-unknown -- -D warnings`
