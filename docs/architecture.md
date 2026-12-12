# Modules & Architecture

`tanukijson` splits JSON processing into Stage 1 structural indexing, three Stage 2 consumption models, unified RFC 6901/9535 querying, fast serialization/minification, the Tesla Valve horizontal prefilter (`tesla`), and the Venturi vertical columnar engine (`venturi`) built cleanly on zero-dependency `std` Rust.

## Module Map

| Module | Core APIs | Implementation |
| :--- | :--- | :--- |
| `json_scan`, `detect` | `scan_compact_into`, `scan_compact_light_into`, `scan_tokens_only_into`, `scan_slim_bitmasks_into`, `scan_slim_bitmasks_par` | Unified SIMD backends emit `StructuralIndex`, `CompactIndex`, `CompactBitmasks`, and `SlimBitmasks` (`bs_block_bits` 1-bit-per-64B escape index) + parallel chunk scan for `>= 8 MiB` inputs; `std::arch::is_x86_feature_detected!` dispatch over AVX-512VBMI2+PCLMULQDQ, AVX2+PCLMULQDQ, SSE4.2, NEON, WASM `simd128`, SWAR |
| `tape` | `parse_tape`, `parse_tape_into`, `for_each_ndjson_tape_batch`, `Tape`, `TapeValue`, `parse_flat`, `FlatArena` | Borrowed zero-copy 8B/word tape (`TapeNode`) with container traversal, 16 KiB L1D NDJSON windows (`for_each_ndjson_window`), `bs_block_bits` skip + AVX2 4× `\uXXXX` BMP unescaping, and zero-tmp owned SOA `FlatArena` |
| `index_parser`, `value`, `numparse`, `intern` | `parse`, `parse_with_scratch`, `ParserScratch`, `Arena`, `Value`, `KnownKey` | Flattened `Arena` SOA storage (`array_elems` + `array_ranges`), open-addressed seeded string interning (`intern_with`, relaxed `StringIndex::reset_with_cap`), branchless SWAR + Clinger + Eisel-Lemire + `BigInt` fallback `numparse`, and reusable `ParserScratch` |
| `ondemand`, `token_ondemand` | `TokenOndemand`, `LazyOndemand`, `LazyValue`, `Ondemand`, `KeyChoker`, `for_each_ndjson_lazy_batch`, `for_each_ndjson_token_batch` | `TokenOndemand` (hoisted token-slice cursors, `ObjectCursor::abandon`/`ArrayCursor::abandon`, `for_each_f64_pair`, `at_pointer`) + `LazyOndemand`/`Ondemand` over `SlimBitmasks`/`CompactIndex` with choked key matching (`KeyChoker`) and iterative `skip_validate()` |
| `query` | `at_pointer`, `at_pointer_root`, `CompiledJsonPath`, `at_path`, `query_path`, `for_each_at_path` | Shared RFC 6901 JSON Pointer & RFC 9535 JSONPath (`impl_arena_query!` across `Arena`, `FlatArena`, `Tape`, `LazyValue`, `TokenValue`) with `for_each_slice_index` |
| `serialize`, `dtoa`, `minify` | `to_string`, `to_string_into`, `TapeValue::to_json_string`, `TapeValue::to_json_into`, `minify`, `minify_into`, `minify_par` | Zero-scan borrowed string copies on `Tape`, AVX-512BW (`>= 16 B`) / SWAR (`< 16 B`) escaping, `to_bcd8` ints, fast `dtoa`, AVX-512VBMI2/AVX2 minifier |
| `raw_value`, `stream`, `pool`, `mmap` | `RawValue`, `StreamParser`, `StreamTapeParser`, `ndjson`, `from_reader`, `WorkerPool`, `clear_tls_pools`, `MmapBuf`, `BoundedFilePool` | Unvalidated `Rc<str>` slices, `ByteStreamCore`-backed `std::io::Read` parsers, zero-dependency `std::thread` work-stealing `WorkerPool`, bounded FD pool (`16`), and read-only `#[cfg(unix)]` `mmap(2)` wrapper |
| `tesla` | `JsonMask`, `AndMask`, `JsonSig512`, `NibblePrefilter`, `PackBuilder`, `PackStore`, `scan_ndjson_*_par` | OR-of-ANDs nibble-cover masks, numeric range masks (`numeric_range`), `[u64; 8]` 4-gram signatures, vectorized `NibblePrefilter`/`memrchr_newline`, lazy candidate `ParserScratch`, stack `[Unit; 16]` fast path, unit-level ASCII check, and `.tnkp` v2 (`TNKP0002` / `Manifest`) disk/`Mmap` pack stores |
| `venturi` | `ProjectionPlan`, `ColumnBatch`, `project_ndjson`, `project_ndjson_par`, `project_stream_par`, `project_document`, `VenturiStore` | Tier 1 Stage-1 Subtree Vaulting + 1-col `try_find_field` fast path -> SoA `ColumnBatch` + `DictGroupAcc`, plus Tier 2 `.tvs`/`.tvc` v2 (`TNKVS002`/`TNKVC002`) shredded stripes (`FOR`/`DELTA`/`RLE`/`INT_DICT`, O(1) `SparseU64Reader`, fused 1-bit sparse eval, `with_verify_crc`, `ZoneMap`, `_residual`, hot tail, Lazy Cracking) |

## Feature Matrix

- `default = ["dom", "query", "tesla", "venturi"]`
- `--no-default-features`: builds the core `std` parser (`tape`, `ondemand`, `minify`, `serialize`, `pool`, `mmap`).
- Individual features: `dom`, `query`, `tesla`, `venturi` (implies `tesla`).

## Local Verification

```bash
cargo fmt --all -- --check
cargo test --release
cargo test --release --no-default-features --lib
cargo test --release --no-default-features --doc
cargo clippy --all-targets -- -D warnings
cargo clippy --no-default-features --lib --target wasm32-unknown-unknown -- -D warnings
RUSTFLAGS="-C target-feature=+simd128" cargo clippy --no-default-features --lib --target wasm32-unknown-unknown -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --all-features
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --no-default-features
```
