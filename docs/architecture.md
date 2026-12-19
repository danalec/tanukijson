# Modules & Architecture

`tanukijson` splits JSON processing into Stage 1 structural + UTF-8 indexing, three Stage 2 consumption models, a built-in zero-dependency typed codec (`codec` + `derive_json!`), SIMD JSONC & RFC 7396 Merge Patch (`jsonc`), unified RFC 6901/9535 querying (`query`), fast serialization/minification, the Tesla Valve horizontal prefilter (`tesla`), the Venturi vertical columnar engine (`venturi`), and the zero-DOM `bpath-simd v0.2.1` graph engine (`graph`) — built with 100% zero external third-party crates across every feature combination (`#![no_std] + alloc` and `std`).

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
| `venturi` | `ProjectionPlan`, `ColumnBatch`, `project_ndjson`, `project_ndjson_par`, `project_stream_par`, `project_document`, `VenturiStore`, `AdaptiveQuery` | Tier 1 Stage-1 Subtree Vaulting, inline `PredField::SlotInline`, hoisted 1-col `ColKind` specialization with register-cached validity -> SoA `ColumnBatch` + direct code-indexed `group_count_dict`/`group_sum_i64_dict`, Tier 2 `.tvs`/`.tvc` v2 (`TNKVS002`/`TNKVC002`) shredded stripes (`FOR`/`DELTA`/`RLE`/stack-hashed `INT_DICT`, O(1) `SparseU64Reader`, cross-signedness fused 1-bit sparse eval, `Arc`-backed `ColCache`, AVX-512 dense `simd_sum`/`simd_minmax`, `ZoneMap::F64.sum_hint: Option<f64>`, `_residual`, hot tail, Lazy Cracking), and Rule 0 + 64-line L1 pilot `AdaptiveQuery` |
| `codec` | `JsonSerialize`, `JsonDeserialize`, `derive_json!`, `from_str`, `from_slice`, `from_jsonc_str`, `to_string`, `to_vec_into`, `for_each_ndjson`, `decode_ndjson_par`, `encode_ndjson_par` | Zero-third-party-crate typed codec (`no_std + alloc` & `std`): speculative 1-instruction in-order `"field":` key matching over `TokenOndemand`, compile-time pre-quoted `{"field":` / `,"field":` raw-pointer stores on `CodecWriter`, zero-copy `&'de str` / `Cow<'de, str>`, 2-way pipelined `write_f64_pair_ptr`, and multi-core `WorkerPool` NDJSON |
| `jsonc` | `strip_jsonc`, `strip_jsonc_in_place`, `parse_tape_auto_in_place`, `parse_flat_auto`, `set_jsonc_field`, `remove_jsonc_field`, `merge_patch_jsonc_preserving` | Offset-preserving whole-pass AVX2/SWAR BOM, comment, and trailing-comma stripper, Rule 0 `AutoFormat` router, surgical comment-preserving field edits, and RFC 7396 JSON Merge Patch |
| `graph` | `JsonGraph`, `BiCsrGraph`, `Landmarks`, `CompactGraph`, `TurnTable`, `PiecewiseLinearProfile` | Zero-DOM NDJSON / `VenturiStore` / GeoJSON graph engine powered by first-party `bpath-simd v0.2.1` (auto-detected AVX-512/AVX2) or portable `bpath v0.2.1`: Dijkstra/`Dial2`, `Bi-ALT` (`0.035 ms`), 8 B/arc `f32` `CompactGraph`, automatic admissible `shortest_path_geo_astar`, turn penalties, FIFO time-dependent routing, SoA `voronoi_into`, and `PackBuilder::add_ndjson_auto_clustered` |

## Feature Matrix

- `default = ["std", "dom", "query", "tesla", "venturi", "graph-simd"]` (zero third-party crates: `tanukijson` + `bpath-simd v0.2.1`).
- `--no-default-features`: builds the 0-crate `#![no_std] + alloc` core (`tape`, `ondemand`, `token_ondemand`, `minify`, `writer`, `jsonc`, `codec` + `derive_json!`).
- Individual features: `std`, `dom`, `query`, `tesla` (`std`), `venturi` (`std` + `tesla`), `graph` (`venturi` + portable `bpath v0.2.1`), `graph-simd` (`venturi` + `bpath-simd v0.2.1`).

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
