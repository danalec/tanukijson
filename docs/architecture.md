# Modules & Architecture

`tanukijson` splits JSON processing into Stage 1 structural indexing, three Stage 2 consumption models, unified RFC 6901/9535 querying, fast serialization/minification, the Tesla Valve horizontal prefilter (`tesla`), and the Venturi vertical columnar engine (`venturi`) built cleanly on zero-dependency `std` Rust.

## Module Map

| Module | Core APIs | Implementation |
| :--- | :--- | :--- |
| `json_scan`, `detect` | `scan_compact_into`, `scan_compact_light_into`, `scan_tokens_only_into`, `scan_slim_bitmasks_into`, `scan_slim_bitmasks_par` | Unified SIMD backends emit `StructuralIndex`, `CompactIndex`, `CompactBitmasks`, and `SlimBitmasks` (`bs_block_bits` 1-bit-per-64B escape index built directly in Pass 1) + parallel chunk scan for `>= 256 KiB` lazy/compact docs, `depth == 1 && c_cnt == 1` close fast path, branchless `write_idx512_bw`, parallel `scan_step_pair128!`, and register-extract `scan_avx2_step!`; runtime dispatch over AVX-512VBMI2+VPCLMULQDQ, AVX2+PCLMULQDQ, SSE4.2, NEON, WASM `simd128`, SWAR |
| `tape` | `parse_tape`, `parse_tape_into`, `for_each_ndjson_tape_batch`, `Tape`, `TapeValue`, `parse_flat`, `FlatArena` | Borrowed zero-copy 8B/word tape (`TapeNode`) with container traversal, 16 KiB L1D NDJSON windows (`for_each_ndjson_window`), `bs_block_bits` skip + AVX2 4× `\uXXXX` BMP unescaping, single-check `safe_tok_end` numeric array fast loop, and zero-tmp owned SOA `FlatArena` |
| `index_parser`, `value`, `numparse`, `intern` | `parse`, `parse_with_scratch`, `ParserScratch`, `Arena`, `Value`, `KnownKey` | Flattened `Arena` SOA storage (`array_elems` + `array_ranges`), open-addressed seeded SSE2/SWAR string interning (`intern_with`, relaxed `StringIndex::reset_with_cap`), pure-GPR Eisel-Lemire + aqrit 2-mul `parse_eight_digits_swar_u64` + 1–4-digit scalar integer peel + `BigInt` fallback `numparse`, and reusable `ParserScratch` |
| `ondemand`, `token_ondemand` | `TokenOndemand`, `LazyOndemand`, `LazyValue`, `Ondemand`, `KeyChoker`, `for_each_ndjson_lazy_batch`, `for_each_ndjson_token_batch` | `TokenOndemand` (`bs_block_bits`-gated key/value backslash checks, branchless `skip_to_close_ptr`, deferred `find_field` position, `parse_f64_pair_cold`, `ObjectCursor::abandon`/`ArrayCursor::abandon`, `at_pointer`) + `LazyOndemand`/`Ondemand` with 16-digit SWAR `fast_uint_digits`, `KeyChoker`, and iterative `skip_validate()` |
| `query` | `at_pointer`, `at_pointer_root`, `CompiledJsonPath`, `at_path`, `query_path`, `for_each_at_path` | Shared RFC 6901 JSON Pointer & strict RFC 9535 JSONPath (I-JSON `±(2^53 - 1)` integer range, quote-specific escapes, recursion/result limits, `impl_arena_query!` across `Arena`, `FlatArena`, `Tape`, `LazyValue`, `TokenValue`) with `for_each_slice_index` |
| `serialize`, `dtoa`, `minify` | `to_string`, `to_string_into`, `TapeValue::to_json_string`, `TapeValue::to_json_into`, `minify`, `minify_into`, `minify_par` | Zero-scan borrowed string copies on `Tape`, AVX-512BW (`>= 16 B`) / SWAR (`< 16 B`) escaping, `to_bcd8` ints, fast `dtoa`, branchless `vpcompressb` AVX-512VBMI2/AVX2 minifier with `core::ptr::copy` handling overlap |
| `raw_value`, `stream`, `pool`, `mmap`, `byte_scan` | `RawValue`, `StreamParser`, `StreamTapeParser`, `ndjson`, `from_reader`, `parallel_stream_file`, `parallel_stream_file_mmap`, `WorkerPool`, `clear_tls_pools`, `MmapBuf`, `BoundedFilePool` | Unvalidated `Rc<str>` slices, `ByteStreamCore`-backed `std::io::Read` parsers, shared `byte_scan` (`memchr_newline`, `trim_ndjson_line`, `is_safe_archive_filename`, `ByteCursor`), zero-dependency `std::thread` `WorkerPool`, safe file + `unsafe` mmap parallel streaming, bounded FD pool (`16`), and read-only `#[cfg(unix)]` `mmap(2)` wrapper |
| `tesla` | `JsonMask`, `AndMask`, `JsonSig512`, `NibblePrefilter`, `PackBuilder`, `PackStore`, `scan_ndjson_*_par` | `JSON_PREFILTER_RANK`-guided OR-of-ANDs nibble-cover masks (`JsonMask`, `NibblePrefilter`), branchless AVX-512 probing with lazy `nl_mask` & `FIND_FIRST` overlapping tail, `ngram::RANK`-compatible `[u64; 8]` 4-gram signatures (64B chunked LUT build), zero-copy in-place `PackBuilder::flush_pack`, deterministic parallel `PackBuilder::add_ndjson`, lazy survivor ASCII validation, and `.tnkp` v2 (`TNKP0002` / `Manifest`) disk/`Mmap` stores |
| `venturi` | `ProjectionPlan`, `ColumnBatch`, `project_ndjson`, `project_ndjson_par`, `project_stream_par`, `project_document`, `VenturiStore` | Tier 1 Stage-1 Subtree Vaulting, inline `PredField::SlotInline`, hoisted 1-col `ColKind` specialization with register-cached validity -> SoA `ColumnBatch` + direct code-indexed `group_count_dict`/`group_sum_i64_dict`, plus Tier 2 `.tvs`/`.tvc` v2 (`TNKVS002`/`TNKVC002`) shredded stripes (`FOR`/`DELTA`/`RLE`/stack-hashed `INT_DICT`, O(1) `SparseU64Reader`, cross-signedness fused 1-bit sparse eval, `Arc`-backed `ColCache`, AVX-512 dense `simd_sum`/`simd_minmax`, `ZoneMap::F64.sum_hint: Option<f64>`, `_residual`, hot tail, Lazy Cracking) |

## Feature Matrix

- `default = ["dom", "query", "tesla", "venturi"]`
- `--no-default-features`: builds the core `std` parser (`tape`, `ondemand`, `minify`, `serialize`, `pool`, `mmap`).
- Individual features: `dom`, `query`, `tesla`, `venturi` (implies `tesla`).

## Local Verification

```bash
cargo fmt --all -- --check
cargo test --all-features --lib
cargo test --release
cargo test --release --no-default-features --lib
cargo test --release --no-default-features --doc
cargo clippy --all-targets -- -D warnings
cargo clippy --target i686-unknown-linux-gnu --all-targets -- -D warnings
cargo clippy --no-default-features --lib --target wasm32-unknown-unknown -- -D warnings
RUSTFLAGS="-C target-feature=+simd128" cargo clippy --no-default-features --lib --target wasm32-unknown-unknown -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --all-features
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --no-default-features
```
