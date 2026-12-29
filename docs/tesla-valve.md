# Tesla Valve Architecture (`tesla`)

Borrowing the physical intuition of Nikola Tesla's 1920 valvular conduit as formalized in [`rgx-paper`](https://github.com/danalec/rgx-paper), `tesla` implements an asymmetric **diodic** query path with zero moving parts: fixed bit/SIMD geometry (`JsonSig512` 4-gram signatures, `JSON_PREFILTER_RANK`-selected `NibblePrefilter`, and OR-of-ANDs `JsonMask` / `AndMask` nibble-cover bitmasks including numeric range masks) settles and discards non-matching NDJSON records or `.tnkp` v2 blocks (`TNKP0002`) at memory bandwidth with **zero false negatives** and **zero Stage-1/Stage-2 parsing**.

Separating `JSON_PREFILTER_RANK` (which penalizes common JSON punctuation and whitespace such as `"`, `:`, `,`, `{`, `}`, `[`, `]`) from `ngram::RANK` keeps persistent `.tvm`/`.tvs` n-gram signatures 100% wire-compatible while eliminating structural false-positive probe selections. On x86-64 AVX-512, `JsonMask` probes pairs branchlessly, computes newline masks lazily only for confirmed candidates, uses an overlapping `limit - 64` tail on `find_first`, and checks a single head vector before entering the 4×-unrolled `memchr`/`memrchr` loops. Signature indexing (`build_sig512_avx512dq` / `avx2`) populates 64-byte chunked LUT windows (`[u64; 67]` / `[u32; 67]`) to eliminate redundant gathers and store-to-load stalls.

Surviving candidates allocate `ParserScratch` lazily and validate UTF-8/ASCII only on matched outputs, while one-time `.tnkp` pack building writes the 32-byte `PackHeader` in-place via zero-copy `PackBuilder::flush_pack`, parallelizes `PackBuilder::add_ndjson` deterministically across cores, and amortizes extent coalescing (`cut_units`, `MAX_EXTENT_GAP`, `[Unit; 16]` stack fast-path for `<= 16` survivors) across repeated `InMemory`, `DiskFile`, and `#[cfg(any(unix, windows))] Mmap` queries.

## When to Use Which Layer

- **Stateless `JsonMask` / `NibblePrefilter` (`scan_ndjson_mask_slice`, `scan_ndjson_mask_slice_par`)**: zero build cost and zero manifest; ideal for selective 1-shot or streaming compact NDJSON (`<= 14–36%` hits).
- **Clustered 64 KiB `.tnkp` (`PackBuilder::add_ndjson_clustered` + `PackStore::query_block_any`)**: best for cold-disk NDJSON with repeated queries on low-cardinality fields (`> 98%` block pruning).
- **Per-doc `.tnkp` (`PackBuilder::add_document` / `add_ndjson`)**: reserve for larger documents (`>= 16 KiB` each), as each `DocMeta` entry adds compact index metadata to `manifest.tvm`.
- **Direct parsing (`LazyOndemand`, `parse_tape_into`, `parse`)**: use for single JSON documents, dense scans (`> 15–25%` hits), or pretty-printed / escape-heavy payloads (`tesla` filters operate on raw UTF-8 bytes without whitespace normalization).

## Example

```rust
use tanukijson::tesla::JsonMask;

let logs = "{\"id\":1,\"status\":\"ok\"}\n{\"id\":2,\"status\":\"error\"}\n";
let mask = JsonMask::literal(br#""status":"error""#).unwrap();
assert_eq!(mask.count_decided_lines(logs.as_bytes()), 1);
```

See [benchmarks.md](benchmarks.md) for measured throughput and pruning results.
