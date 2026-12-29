// SPDX-License-Identifier: AGPL-3.0-only

//! Standalone zero-third-party-dependency multi-core SIMD JSON engine (`#![no_std] + alloc` and `std`).
//!
//! Dispatches AVX-512 (F/BW/VL/VBMI2 + PCLMULQDQ), AVX2 + PCLMULQDQ, SSE4.2/SSSE3, ARM64 NEON,
//! WebAssembly `simd128`, or 64-bit SWAR/scalar at runtime across Stage 1 ([`json_scan`], [`detect`]),
//! Stage 2 ([`tape`], [`index_parser`]/[`value`], [`ondemand`], `query` RFC 6901/9535),
//! serialization/minification/streaming (`to_string`, [`minify()`](fn@minify), [`RawValue`],
//! Tesla Valve diodic prefiltering (`tesla`), Venturi laminar/columnar projection (`venturi`),
//! and the zero-DOM `bpath-simd` graph engine (`graph`).
//!
//! ```rust
//! use tanukijson::{parse_tape, JsonParseError};
//! let tape = parse_tape(r#"{"user":{"id":42,"tags":["fast","simd"]}}"#)?;
//! let root = tape.root();
//! assert_eq!(root.get("user").and_then(|u| u.get("id")).and_then(|v| v.as_i64()), Some(42));
//! assert_eq!(root.get("user").and_then(|u| u.get("tags")).and_then(|t| t.get_index(1)).and_then(|v| v.as_str()), Some("simd"));
//! assert_eq!(
//!     root.to_json_string(),
//!     r#"{"user":{"id":42,"tags":["fast","simd"]}}"#
//! );
//! # Ok::<(), JsonParseError>(())
//! ```
//!
//! ```rust
//! use tanukijson::{LazyOndemand, JsonParseError};
//! let mut doc = LazyOndemand::new(r#"{"skip":[1,2,3],"hits":99}"#)?;
//! assert_eq!(doc.root()?.find_field_with("hits", |v| v.as_i64())?, Some(Some(99)));
//! # Ok::<(), JsonParseError>(())
//! ```
//!
//! ```rust
//! use tanukijson::{minify, JsonParseError};
//! assert_eq!(minify("{\n  \"a\": 1,\n  \"b\": true\n}")?, r#"{"a":1,"b":true}"#);
//! # Ok::<(), JsonParseError>(())
//! ```
//!
//! Disable default features (`default-features = false`) for a pure `#![no_std] + alloc` core with zero external crate dependencies (`tape` + `ondemand` + `minify` + `writer` + `jsonc` + `codec`),
//! and selectively opt in to `dom`, `query`, `tesla`, `venturi`, `graph`, or `graph-simd`.
#![cfg_attr(not(any(test, feature = "std")), no_std)]
#![cfg_attr(docsrs, feature(doc_cfg))]
extern crate alloc;
#[cfg(any(test, feature = "std"))]
extern crate std;
#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
pub(crate) mod x86_arch {
    #[cfg(target_arch = "x86")]
    pub(crate) use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    pub(crate) use core::arch::x86_64::*;
}
macro_rules! x86_sse2 {
    ($($it:item)*) => { $(#[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), target_feature = "sse2"))] $it)* };
}
pub(crate) use x86_sse2;
macro_rules! impl_methods {
    ($($(#[$m:meta])* $vis:vis fn $name:ident $(<$($lt:lifetime),+>)? ($($arg:tt)*) $(-> $ret:ty)? => $body:expr;)*) => {
        $($(#[$m])* $vis fn $name $(<$($lt),+>)? ($($arg)*) $(-> $ret)? { $body })*
    };
}
macro_rules! dispatch_arch {
    (
        $(avx512f($cf:expr) => $ef:expr,)*
        $(avx512($c512:expr) => $e512:expr,)*
        $(avx2($c2:expr) => $e2:expr,)*
        $(sse($csse:expr) => $esse:expr,)*
        $(neon($cn:expr) => $en:expr,)*
        $(wasm($cw:expr) => $ew:expr,)*
        scalar => $escalar:expr $(,)?
    ) => {{
        let _feats = crate::detect::features_bits();
        let _ = _feats;
        $(#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        if (_feats & crate::detect::F_AVX512F_MASK) == crate::detect::F_AVX512F_MASK && ($cf) {
            return $ef;
        })*
        $(#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        if (_feats & crate::detect::F_AVX512BW_MASK) == crate::detect::F_AVX512BW_MASK && ($c512) {
            return $e512;
        })*
        $(#[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), target_feature = "sse2"))]
        if (_feats & crate::detect::F_AVX2_MASK) == crate::detect::F_AVX2_MASK && ($c2) {
            return $e2;
        })*
        $(#[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), target_feature = "sse2"))]
        if $csse { return $esse; })*
        $(#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        if $cn { return $en; })*
        $(#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        if $cw { return $ew; })*
        $escalar
    }};
}
macro_rules! impl_num_accessors {
    ($self:ident, $as_num:ident) => {
        crate::impl_methods!(
            #[inline] pub fn as_i64(&$self) -> Option<i64> => $self.$as_num().and_then(|n| n.as_i64());
            #[inline] pub fn as_u64(&$self) -> Option<u64> => $self.$as_num().and_then(|n| n.as_u64());
            #[inline] pub fn as_f64(&$self) -> Option<f64> => $self.$as_num().map(|n| n.as_f64());
        );
    };
}
pub(crate) use {dispatch_arch, impl_methods, impl_num_accessors};
pub mod bitmask_tape;
pub(crate) mod bpath_prim;
pub(crate) mod byte_scan;
pub mod codec;
#[allow(dead_code)]
pub mod detect;
mod dtoa;
pub mod error;
#[cfg(test)]
#[allow(dead_code)]
pub(crate) mod fuzzkit;
pub mod geo_exact;
#[cfg(any(feature = "graph", feature = "graph-simd"))]
#[cfg_attr(docsrs, doc(cfg(any(feature = "graph", feature = "graph-simd"))))]
pub mod graph;
pub mod index_parser;
mod intern;
pub mod json_scan;
pub mod jsonc;
pub mod minify;
#[cfg(feature = "std")]
#[cfg_attr(docsrs, doc(cfg(feature = "std")))]
pub mod mmap;
mod numparse;
pub mod ondemand;
pub mod parser;
pub mod pool;
mod pow5_table;
#[cfg(feature = "query")]
#[cfg_attr(docsrs, doc(cfg(feature = "query")))]
pub mod query;
pub mod raw_value;
mod serialize;
#[cfg(feature = "std")]
#[cfg_attr(docsrs, doc(cfg(feature = "std")))]
pub mod stream;
pub mod tape;
#[cfg(feature = "tesla")]
#[cfg_attr(docsrs, doc(cfg(feature = "tesla")))]
pub mod tesla;
pub mod token_ondemand;
pub mod utf8;
pub mod value;
#[cfg(feature = "venturi")]
#[cfg_attr(docsrs, doc(cfg(feature = "venturi")))]
pub mod venturi;
pub mod writer;
pub use bitmask_tape::{
    BitmaskPredicate, BitmaskPredicateTape, IteDag, IteNode, KleeneBool, KleeneMask64,
    Op as BitmaskOp, PredicateConstraints, TermId, Val as BitmaskVal,
};
pub use bpath_prim::{EpochSparseMap, OCC3_SLOTS, Occ3Tree};
pub use codec::{
    CodecError, CodecReader, CodecWriter, IgnoredAny, JsonDeserialize, JsonMapKey,
    JsonMapKeyEncode, JsonSerialize, MapKeyStr, RawJson,
};
pub use error::{ErrorCategory, JsonError, JsonResult};
pub use geo_exact::{
    GjkCert2D, GjkPolytopeCert3D, SimplexCache48, StackExpansion, det2_sign_exact, dot3_sign_exact,
    orient2d_sign_exact, orient3d_sign_exact, point_in_polygon_exact, segments_intersect_exact,
    sv_gjk_convex_polygons_2d, sv_gjk_polytope_box_certify_3d, triple_sign_exact,
    verify_polytope_box_cert_3d,
};
#[cfg(any(feature = "graph", feature = "graph-simd"))]
#[cfg_attr(docsrs, doc(cfg(any(feature = "graph", feature = "graph-simd"))))]
pub use graph::{
    BiCsrGraph, CompactGraph, DiodicityResult, FpsResult, GeoMetric, GraphError, JsonGraph,
    Landmarks, PiecewiseLinearProfile, TeslaValveConfig, TeslaValveStats, TurnRule, TurnTable,
    VenturiCutArc, VenturiFluxStats, VenturiJoinStats, VenturiStation, VenturiThroatResult,
};
pub use index_parser::ParserScratch;
#[cfg(feature = "dom")]
#[cfg_attr(docsrs, doc(cfg(feature = "dom")))]
pub use index_parser::parse_with_scratch;
pub use intern::KnownKey;
pub use json_scan::{
    SlimBitmasks, has_avx2, has_avx2_pclmulqdq, has_avx512_json, has_sse42, scan_bitmasks_into,
    scan_compact_into, scan_compact_light_into, scan_slim_bitmasks_bytes_into,
    scan_slim_bitmasks_into, scan_tokens_only_bytes_into, scan_tokens_only_into,
};
pub use jsonc::{
    AutoFormat, has_leading_jsonc, is_jsonc_candidate, merge_patch_json,
    merge_patch_jsonc_preserving, parse_flat_auto, parse_flat_auto_bytes_into,
    parse_tape_auto_in_place, parse_tape_jsonc_in_place, remove_jsonc_field, set_jsonc_field,
    strip_jsonc, strip_jsonc_in_place, strip_jsonc_into, strip_jsonc_str_in_place,
};
#[cfg(feature = "dom")]
#[cfg_attr(docsrs, doc(cfg(feature = "dom")))]
pub use jsonc::{merge_patch_arena, parse_auto, parse_auto_bytes, parse_jsonc};
pub use minify::{
    minify, minify_bytes_checked, minify_bytes_checked_in_place, minify_bytes_checked_into,
    minify_bytes_into, minify_in_place, minify_into, minify_par, minify_par_bytes_checked,
    minify_par_bytes_checked_into, minify_par_into,
};
pub use ondemand::{
    KeyChoker, LazyOndemand, LazyValue, Ondemand, for_each_ndjson_lazy_batch,
    for_each_ndjson_lazy_batch_bytes, for_each_ndjson_lazy_batch_par,
};
pub use parser::JsonParseError;
#[cfg(feature = "dom")]
#[cfg_attr(docsrs, doc(cfg(feature = "dom")))]
pub use parser::{
    parse, to_string, to_string_into, to_string_par, to_string_pretty, to_string_pretty_into,
    to_string_pretty_par,
};
#[cfg(all(feature = "dom", feature = "std"))]
#[cfg_attr(docsrs, doc(cfg(all(feature = "dom", feature = "std"))))]
pub use parser::{to_writer, to_writer_pretty};
pub use pool::{WorkerPool, clear_tls_pools, effective_threads, global_pool, set_global_threads};
#[cfg(feature = "query")]
#[cfg_attr(docsrs, doc(cfg(feature = "query")))]
pub use query::{CompiledJsonPath, QueryError, json_path_to_pointer};
pub use raw_value::RawValue;
#[cfg(feature = "venturi")]
#[cfg_attr(docsrs, doc(cfg(feature = "venturi")))]
pub use stream::ColumnBatchStreamIter;
#[cfg(feature = "std")]
#[cfg_attr(docsrs, doc(cfg(feature = "std")))]
pub use stream::{
    LazyNdJsonIter, ReaderStream, StreamTapeParser, from_reader, parallel_stream_file,
    parallel_stream_file_mmap,
};
#[cfg(all(feature = "dom", feature = "std"))]
#[cfg_attr(docsrs, doc(cfg(all(feature = "dom", feature = "std"))))]
pub use stream::{NdJsonIter, StreamParser, ndjson};
pub use tape::{
    FlatArena, FlatValue, Tape, TapeNode, TapeValue, for_each_ndjson_tape_batch,
    for_each_ndjson_tape_batch_bytes, for_each_ndjson_tape_batch_par, parse_flat,
    parse_flat_bytes_into, parse_flat_into, parse_tape, parse_tape_bytes_into, parse_tape_into,
};
#[cfg(feature = "tesla")]
#[cfg_attr(docsrs, doc(cfg(feature = "tesla")))]
pub use tesla::{
    ByteClass, DEFAULT_PAR_CHUNK_BYTES, JsonMask, JsonSig512, LineMatch, MaskBranch,
    NibblePrefilter, is_doc_prefilter_literal,
};
pub use token_ondemand::{
    ArrayCursor, ObjectCursor, StringSpan, TokenOndemand, TokenValue, for_each_ndjson_token_batch,
    for_each_ndjson_token_batch_bytes,
};
pub use utf8::{validate_utf8, validate_utf8_str};
#[cfg(feature = "dom")]
#[cfg_attr(docsrs, doc(cfg(feature = "dom")))]
pub use value::{Arena, Value};
pub use value::{Number, escape_json_string, write_escaped};
#[cfg(feature = "venturi")]
#[cfg_attr(docsrs, doc(cfg(feature = "venturi")))]
pub use venturi::{
    AdaptiveQuery, AdaptiveStats, ColKind, ColSpec, ColumnBatch, EngineRoute, ProjectionPlan,
    SelectionMask,
};
#[cfg(feature = "std")]
#[cfg_attr(docsrs, doc(cfg(feature = "std")))]
pub use writer::JsonIoWriter;
pub use writer::{JsonWriter, NonFiniteFloatError};
/// Float parsing trait backed by the bundled RFC 8259 decimal parser.
pub trait ParseFloat: Sized {
    /// Parse a JSON float string.
    #[allow(clippy::result_unit_err)]
    fn parse(s: &str) -> Result<Self, ()>;
}
/// Deprecated alias trait for [`ParseFloat`].
#[deprecated(since = "0.3.0", note = "use ParseFloat instead")]
pub trait NoStdFloat: ParseFloat {}
#[allow(deprecated)]
impl<T: ParseFloat> NoStdFloat for T {}
/// Parse a JSON number using the bundled RFC 8259 decimal parser.
#[allow(clippy::result_unit_err)]
pub fn parse_decimal(s: &str) -> Result<f64, ()> {
    numparse::parse_decimal(s)
}
impl ParseFloat for f64 {
    fn parse(s: &str) -> Result<Self, ()> {
        parse_decimal(s)
    }
}
impl ParseFloat for f32 {
    fn parse(s: &str) -> Result<Self, ()> {
        let v = parse_decimal(s)?;
        let f = v as f32;
        if f.is_finite() { Ok(f) } else { Err(()) }
    }
}
