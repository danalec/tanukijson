# Venturi Architecture (`venturi`)

Where [`tesla`](tesla-valve.md) acts as a horizontal diodic valve (discarding sparse noise in raw UTF-8 bytes before parsing), `venturi` implements the antithetical **vertical constriction**: it narrows the active cross-section of JSON streams and datasets by projecting only requested RFC 6901 paths (including numeric array indices like `/items/0/price`) into L1/L2-resident Structure-of-Arrays (`ColumnBatch`) batches and typed v2 columnar `.tvs`/`.tvc` stripes (`TNKVS002`/`TNKVC002`).

## When to Use Which Layer

- **Tier 1 — Stateless Laminar Projector (`project_ndjson`, `project_ndjson_par`, `project_stream`, `project_stream_par`, `project_document`)**: zero-dependency `std`, zero build cost, and exact RFC 8259 semantics (including inline key prediction via `PredField::SlotInline`, hoisted 1-column `ColKind` specialization with register-cached validity accumulation over `try_find_field`, direct code-indexed single-batch `group_count_dict`/`group_sum_i64_dict` without `HashMap` clones, and parallel `>= 256 KiB` Stage 1 scanning for `LazyOndemand`). Ideal for dense scans (`> 15–35%` hits), full aggregations/histograms (`SUM`, `MIN`, `MAX`, `GROUP BY`), numeric/range/negation predicates, short strings (`< 4` bytes), pretty-printed or `\uXXXX`-escaped JSON, root arrays of objects, and single giant JSON documents (via Stage-1 `popcnt`/BMI2 Subtree Vaulting and `depth == 1 && c_cnt == 1` close fast-path).
- **Tier 2 — Persistent Shredded Stripes (`VenturiStore`, `VenturiQuery`, `LazyVenturiQuery`)**: supports `InMemory`, `DiskFile` (+ `BoundedFilePool`), `#[cfg(any(unix, windows))] Mmap` (`open_mmap`), and `open_lazy_file`. Best for repeated queries on uniformly scattered data (e.g., `1/200` without physical clustering), range/low-cardinality queries (saturated-early-exit 512-bit Bloom / `JsonSig512` `ZoneMap` pruning with `ZoneMap::F64.sum_hint: Option<f64>` for safe v1 compatibility, `O(1)` metadata-only `MIN`/`MAX`/`SUM`, O(1) random-access `SparseU64Reader`, cross-signedness fused 1-bit bitmap + sparse predicate evaluation across `I64*` over `U64` and `U64*` over `I64`, stack-hashed `INT_DICT` encoding, fast byte-aligned `unpack_bits` widths, `Arc`-backed stripe `ColCache`, dual-accumulator AVX-512 `simd_sum`/`simd_minmax`, opt-in per-query CRC verification via `with_verify_crc(bool)` defaulting to `false`), continuously appended logs (`hot_tail.ndjson` + `set_auto_seal_rows`), and on-demand Lazy Cracking (`open_lazy` / `open_lazy_file` + `query_lazy` with single-batch projection).
- **Lossless Semi-Structured Fallback**: fields that are rare or change types across rows stay intact in a per-stripe `_residual` JSON column so queries and `reconstruct_rows()` remain lossless with zero false negatives.
- **Hybrid Tesla-Venturi (`where_raw_contains` + `JsonMask`)**: fuses horizontal `JsonMask`/`AndMask`/`JsonSig512` SIMD prefiltering with vertical Venturi `ColumnBatch`/`LazyOndemand`/SWAR extraction.

## Examples

### Tier 1: Syntax-Immune Projection & Aggregation

```rust
use tanukijson::venturi::{ColKind, ColSpec, ColumnBatch, ProjectionPlan, project_stream};
use tanukijson::ParserScratch;

let input = r#"
{ "id": 1, "status": "err\u006fr", "metrics": { "latency_us": 9400 } }
{ "id": 2, "status": "ok",         "metrics": { "latency_us": 120 } }
"#;

let plan = ProjectionPlan::compile(&[
    ColSpec { pointer: "/id", kind: ColKind::U64 },
    ColSpec { pointer: "/status", kind: ColKind::DictStr },
    ColSpec { pointer: "/metrics/latency_us", kind: ColKind::I64 },
]).unwrap();

let mut scratch = ParserScratch::with_capacity(16 * 1024);
let mut batch = ColumnBatch::with_capacity(&plan, 2048);
let mut ids = Vec::new();
project_stream(input, &plan, &mut scratch, &mut batch, |b| {
    let mut sel = b.all_selected();
    b.filter_dict_ne(1, "ok", &mut sel);
    b.filter_i64_gt(2, 8_900, &mut sel);
    b.collect_u64(0, &sel, &mut ids);
}).unwrap();
assert_eq!(ids, vec![1]);
```

### Tier 2: Lazy Cracking & Hot Tail

```rust,no_run
use std::path::Path;
use tanukijson::venturi::VenturiStore;

let mut store = VenturiStore::open_lazy_file(
    Path::new("/tmp/store"),
    Path::new("events.ndjson"),
    Default::default(),
)?;
let (ids, _stats) = store
    .query_lazy()
    .where_dict_eq("/status", "error")
    .where_i64_gt("/latency_us", 8_900)
    .collect_u64("/id")?;
# Ok::<(), tanukijson::venturi::StoreError>(())
```
