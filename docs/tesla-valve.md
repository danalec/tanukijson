# Tesla Valve Architecture (`tesla`)

Borrowing the physical intuition of Nikola Tesla's 1920 valvular conduit as formalized in [`rgx-paper`](https://github.com/danalec/rgx-paper), `tesla` implements an asymmetric **diodic** query path with zero moving parts: fixed bit/SIMD geometry (`JsonSig512` 4-gram signatures, `NibblePrefilter`, and OR-of-ANDs `JsonMask` / `AndMask` nibble-cover bitmasks including numeric range masks) settles and discards non-matching NDJSON records or `.tnkp` v2 blocks (`TNKP0002`) at memory bandwidth with **zero false negatives** and **zero Stage-1/Stage-2 parsing**.

Surviving candidates allocate `ParserScratch` lazily and pay for RFC 8259 parsing only after pruning, while one-time `.tnkp` pack indexing (`cut_units`, `MAX_EXTENT_GAP` hole-skipping, `[Unit; 16]` stack fast-path for `<= 16` survivors, and unit-level SIMD ASCII validation) amortizes across repeated queries (`InMemory`, `DiskFile`, and `#[cfg(unix)] Mmap`).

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
