# Changelog

All notable changes to `tanukijson` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
