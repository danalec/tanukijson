// SPDX-License-Identifier: AGPL-3.0-only

//! Stage 2 of the tanukijson two-stage parser: single-pass Stage-2 parsers for `Arena`, [`Tape`], and `FlatArena` (`#![no_std] + alloc` and `std`).
use super::json_scan::{self, CompactIndex, SlimBitmasks};
use super::parser::JsonParseError;
use super::tape::Tape;
#[cfg(feature = "dom")]
use super::tape::{LEN28_MASK, def_tape_walker, with_scratch_tape};
#[cfg(feature = "dom")]
use super::value::{Arena, Value};
use alloc::{format, string::String, vec::Vec};
use core::str;
/// Reusable Stage-1 scratch buffer for zero-overhead repeated parses.
#[derive(Clone, Debug, Default)]
pub struct ParserScratch {
    pub(crate) index: CompactIndex,
    pub(crate) slim_bitmasks: SlimBitmasks,
    pub(crate) tape: Tape<'static>,
    #[cfg(feature = "dom")]
    pub(crate) dom_staging: Vec<(u32, Value)>,
    #[cfg(feature = "dom")]
    pub(crate) dom_dedup_seen: crate::bpath_prim::GenStamp,
}
impl ParserScratch {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn with_capacity(bytes_len: usize) -> Self {
        Self {
            index: CompactIndex::with_capacity(bytes_len),
            slim_bitmasks: SlimBitmasks::with_capacity(bytes_len),
            tape: Tape::new(),
            #[cfg(feature = "dom")]
            dom_staging: Vec::new(),
            #[cfg(feature = "dom")]
            dom_dedup_seen: crate::bpath_prim::GenStamp::default(),
        }
    }
    pub(crate) fn for_tokens(bytes_len: usize) -> Self {
        Self {
            index: CompactIndex::with_capacity_for_tokens(bytes_len),
            slim_bitmasks: SlimBitmasks::default(),
            tape: Tape::new(),
            #[cfg(feature = "dom")]
            dom_staging: Vec::new(),
            #[cfg(feature = "dom")]
            dom_dedup_seen: crate::bpath_prim::GenStamp::default(),
        }
    }
    pub(crate) fn for_slim(bytes_len: usize) -> Self {
        Self {
            index: CompactIndex::default(),
            slim_bitmasks: SlimBitmasks::with_capacity(bytes_len),
            tape: Tape::new(),
            #[cfg(feature = "dom")]
            dom_staging: Vec::new(),
            #[cfg(feature = "dom")]
            dom_dedup_seen: crate::bpath_prim::GenStamp::default(),
        }
    }
}
#[inline]
pub(crate) fn check_doc_bytes(bytes: &[u8]) -> Result<(), JsonParseError> {
    if bytes.len() >= u32::MAX as usize {
        return Err(error_at_static(
            &[],
            0,
            "Input exceeds maximum supported size (4 GiB - 1)",
        ));
    }
    Ok(())
}
#[inline]
pub(crate) fn check_doc_len(input: &str) -> Result<&[u8], JsonParseError> {
    let bytes = input.as_bytes();
    check_doc_bytes(bytes)?;
    Ok(bytes)
}
/// Stage-1 length guard + token-only scan shared by raw byte and UTF-8 `&str` parsers.
#[inline]
fn stage1_scan_impl(
    bytes: &[u8],
    scratch: &mut ParserScratch,
    validate_utf8: bool,
) -> Result<(), JsonParseError> {
    check_doc_bytes(bytes)?;
    if validate_utf8 {
        json_scan::scan_tokens_only_bytes_into(bytes, &mut scratch.index);
    } else {
        json_scan::scan_tokens_only_into(bytes, &mut scratch.index);
    }
    if scratch.index.end_in_string {
        return Err(unterminated_string_error(bytes, &scratch.index));
    }
    if scratch.index.tokens.is_empty() {
        return Err(error_at_static(
            bytes,
            bytes.len(),
            "Unexpected end of input",
        ));
    }
    Ok(())
}
/// Stage-1 length guard + token-only scan for raw byte slices.
#[inline]
pub(crate) fn stage1_scan_bytes(
    bytes: &[u8],
    scratch: &mut ParserScratch,
) -> Result<(), JsonParseError> {
    stage1_scan_impl(bytes, scratch, true)
}
/// Shared Stage-1 length guard + token-only scan used by Tape, FlatArena, and Arena parsers.
#[inline]
pub(crate) fn stage1_scan_tokens<'a>(
    input: &'a str,
    scratch: &mut ParserScratch,
) -> Result<&'a [u8], JsonParseError> {
    let bytes = input.as_bytes();
    stage1_scan_impl(bytes, scratch, false)?;
    Ok(bytes)
}
/// Sort `(key_id, val)` entries by `key_id`, keeping the last value on duplicates; returns new length.
#[cfg(feature = "dom")]
#[inline]
pub(crate) fn dedup_kv_slice<V: Copy>(slice: &mut [(u32, V)]) -> usize {
    slice.sort_by_key(|e| e.0);
    let mut w = 0usize;
    for r in 0..slice.len() {
        if w > 0 && slice[w - 1].0 == slice[r].0 {
            slice[w - 1].1 = slice[r].1;
        } else {
            slice[w] = slice[r];
            w += 1;
        }
    }
    w
}
/// Join serialized JSON chunks into a single contiguous `String`.
#[inline]
pub(crate) fn par_join_json(chunks: Vec<Vec<u8>>) -> String {
    let total: usize = chunks.iter().map(|c| c.len()).sum();
    let mut out = Vec::with_capacity(total);
    for c in chunks {
        out.extend_from_slice(&c);
    }
    // SAFETY: chunks only contain valid ASCII JSON syntax and UTF-8 string payloads.
    unsafe { String::from_utf8_unchecked(out) }
}
/// Partition an NDJSON byte slice (`>= 256 KiB` with >1 thread) into newline-aligned parallel slices.
pub(crate) fn par_ndjson_byte_chunks(bytes: &[u8], min_chunk: usize) -> Option<Vec<&[u8]>> {
    let threads = crate::pool::effective_threads();
    if threads <= 1 || bytes.len() < 262_144 {
        return None;
    }
    let step = (bytes.len() / (threads * 2).max(2)).max(min_chunk);
    let mut chunks = Vec::new();
    let mut off = 0usize;
    while off < bytes.len() {
        let approx = (off + step).min(bytes.len());
        let end = if approx < bytes.len() {
            crate::byte_scan::memchr_newline(&bytes[approx..])
                .map_or(bytes.len(), |nl| approx + nl + 1)
        } else {
            bytes.len()
        };
        chunks.push(&bytes[off..end]);
        off = end;
    }
    Some(chunks)
}
/// Partition an NDJSON document (`>= 256 KiB` with >1 thread) into newline-aligned parallel slices.
pub(crate) fn par_ndjson_chunks(input: &str, min_chunk: usize) -> Option<Vec<&str>> {
    let chunks = par_ndjson_byte_chunks(input.as_bytes(), min_chunk)?;
    // SAFETY: `input` is valid UTF-8 and every split boundary is either `0`, `input.len()`, or immediately after ASCII `b'\n'`.
    Some(
        chunks
            .into_iter()
            .map(|b| unsafe { core::str::from_utf8_unchecked(b) })
            .collect(),
    )
}
/// Decode a single RFC 6901 JSON Pointer reference token (`~1` -> `/`, `~0` -> `~`) into `out`.
/// On malformed escape, returns `Err(byte_offset_of_tilde)`.
pub(crate) fn decode_rfc6901_segment_into(raw: &str, out: &mut String) -> Result<(), usize> {
    out.clear();
    let bytes = raw.as_bytes();
    if !bytes.contains(&b'~') {
        out.push_str(raw);
        return Ok(());
    }
    out.reserve(bytes.len());
    let (mut i, mut start) = (0usize, 0usize);
    while i < bytes.len() {
        if bytes[i] == b'~' {
            if i > start {
                out.push_str(&raw[start..i]);
            }
            match bytes.get(i + 1) {
                Some(b'0') => out.push('~'),
                Some(b'1') => out.push('/'),
                _ => return Err(i),
            }
            i += 2;
            start = i;
        } else {
            i += 1;
        }
    }
    if start < bytes.len() {
        out.push_str(&raw[start..]);
    }
    Ok(())
}
/// Encode a literal segment into RFC 6901 escaped form (`~` -> `~0`, `/` -> `~1`).
#[allow(dead_code)]
pub(crate) fn encode_rfc6901_segment_into(seg: &str, out: &mut String) {
    for ch in seg.chars() {
        match ch {
            '~' => out.push_str("~0"),
            '/' => out.push_str("~1"),
            _ => out.push(ch),
        }
    }
}
#[cfg(feature = "dom")]
type ArenaBuildState = (
    Arena,
    (u64, u64),
    Vec<(u32, Value)>,
    crate::bpath_prim::GenStamp,
);

#[cfg(feature = "dom")]
def_tape_walker!(
    tape_to_arena,
    ArenaBuildState,
    Value,
    Value::Null,
    Value::Bool,
    Value::I64,
    Value::U64,
    Value::F64,
    |a: &mut ArenaBuildState, s: &str| {
        Value::String(a.0.intern_str_seeded_mode::<AES>(s, a.1).0)
    },
    |a: &mut ArenaBuildState, t: &Tape<'_>, mut c: usize, end: usize, len: usize| {
        let start = a.0.begin_array(len);
        let mut i = 0usize;
        while c < end {
            let (v, nxt) = tape_to_arena::<AES>(t, c, a);
            unsafe { a.0.write_array_elem(start + i, v) };
            i += 1;
            c = nxt;
        }
        Value::Array(a.0.finish_array(start, i, len))
    },
    |a: &mut ArenaBuildState, t: &Tape<'_>, mut c: usize, end: usize, count: usize| {
        let base = a.2.len();
        if a.2.capacity() - base < count {
            crate::bpath_prim::vec_reserve_cold(&mut a.2, count);
        }
        let use_stamp = count > 32;
        let epoch = if use_stamp {
            a.3.next_epoch(a.0.strings().len().max(64))
        } else {
            0
        };
        let (mut obj_bloom, mut dup_cand, mut prev_kid, mut unsorted) = (0u64, false, 0u32, false);
        while c < end {
            let Some((k, vi)) = t.resolve_str_at(c) else {
                break;
            };
            let (kid, existed) = a.0.intern_str_seeded_mode::<AES>(k, a.1);
            let kid32 = kid as u32;
            if a.2.len() > base && kid32 <= prev_kid {
                unsorted = true;
            }
            prev_kid = kid32;
            if use_stamp {
                if a.3.mark_and_check(kid, epoch) {
                    dup_cand = true;
                }
            } else {
                let bit = 1u64 << (kid32 & 63);
                dup_cand |= existed && (obj_bloom & bit) != 0;
                obj_bloom |= bit;
            }
            let (v, nxt) = tape_to_arena::<AES>(t, vi, a);
            crate::bpath_prim::fast_push(&mut a.2, (kid32, v));
            c = nxt;
        }
        Value::Object(a.0.push_object_staged(&mut a.2, base, dup_cand, unsorted))
    }
);

#[cfg(feature = "dom")]
fn run_tape_to_arena(tape: &Tape<'_>, ctx: &mut ArenaBuildState) -> Value {
    #[cfg(all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ))]
    {
        if crate::detect::bmi2_popcnt() && crate::detect::aes() {
            #[target_feature(enable = "bmi1,bmi2,lzcnt,popcnt,aes")]
            unsafe fn run_bmi_aes(tape: &Tape<'_>, ctx: &mut ArenaBuildState) -> Value {
                tape_to_arena::<true>(tape, 0, ctx).0
            }
            return unsafe { run_bmi_aes(tape, ctx) };
        }
        if crate::detect::bmi2_popcnt() {
            #[target_feature(enable = "bmi1,bmi2,lzcnt,popcnt")]
            unsafe fn run_bmi(tape: &Tape<'_>, ctx: &mut ArenaBuildState) -> Value {
                tape_to_arena::<false>(tape, 0, ctx).0
            }
            return unsafe { run_bmi(tape, ctx) };
        }
    }
    tape_to_arena::<false>(tape, 0, ctx).0
}
/// Parse `input` into a fresh [`Arena`] using a reusable [`ParserScratch`].
#[cfg(feature = "dom")]
pub fn parse_with_scratch(
    input: &str,
    scratch: &mut ParserScratch,
) -> Result<Arena, JsonParseError> {
    let seeds = super::intern::process_seeds();
    let mut staging = core::mem::take(&mut scratch.dom_staging);
    staging.clear();
    let dedup_seen = core::mem::take(&mut scratch.dom_dedup_seen);
    let mut staging_slot = Some((staging, dedup_seen));
    let res = with_scratch_tape(input, scratch, |tape| {
        let (st, ds) = staging_slot.take().unwrap();
        let wl = tape.words.len();
        let mut ctx = (
            Arena::with_capacity((wl / 4).max(8), (wl / 12).max(8), (wl / 10).max(8)),
            seeds,
            st,
            ds,
        );
        ctx.0.set_source_hint(input.len());
        let root = run_tape_to_arena(tape, &mut ctx);
        ctx.0.set_root(root);
        staging_slot = Some((ctx.2, ctx.3));
        ctx.0
    });
    if let Some((st, ds)) = staging_slot {
        scratch.dom_staging = st;
        scratch.dom_dedup_seen = ds;
    }
    res
}
#[cfg(feature = "dom")]
pub(super) fn parse_indexed(input: &str) -> Result<Arena, JsonParseError> {
    crate::pool::with_tls_scratch(|scratch| parse_with_scratch(input, scratch))
}
#[cfg(all(
    any(target_arch = "x86_64", target_arch = "x86"),
    target_feature = "sse2"
))]
#[target_feature(enable = "avx2")]
unsafe fn find_ctrl_avx2(ptr: *const u8, len: usize) -> Option<usize> {
    use crate::x86_arch::*;
    let c1f = _mm256_set1_epi8(0x1F);
    let mut i = 0usize;
    while i + 64 <= len {
        let v0 = unsafe { _mm256_loadu_si256(ptr.add(i) as *const __m256i) };
        let v1 = unsafe { _mm256_loadu_si256(ptr.add(i + 32) as *const __m256i) };
        let m0 = _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_max_epu8(v0, c1f), c1f)) as u32;
        if m0 != 0 {
            return Some(i + m0.trailing_zeros() as usize);
        }
        let m1 = _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_max_epu8(v1, c1f), c1f)) as u32;
        if m1 != 0 {
            return Some(i + 32 + m1.trailing_zeros() as usize);
        }
        i += 64;
    }
    while i + 32 <= len {
        let v = unsafe { _mm256_loadu_si256(ptr.add(i) as *const __m256i) };
        let m = _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_max_epu8(v, c1f), c1f)) as u32;
        if m != 0 {
            return Some(i + m.trailing_zeros() as usize);
        }
        i += 32;
    }
    let tail = unsafe { _mm256_loadu_si256(ptr.add(len - 32) as *const __m256i) };
    let m = _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_max_epu8(tail, c1f), c1f)) as u32;
    (m != 0).then(|| len - 32 + m.trailing_zeros() as usize)
}

#[cfg(all(
    any(target_arch = "x86_64", target_arch = "x86"),
    target_feature = "sse2"
))]
#[target_feature(enable = "avx2")]
unsafe fn find_backslash_avx2(ptr: *const u8, len: usize) -> Option<usize> {
    use crate::x86_arch::*;
    let bsv = _mm256_set1_epi8(b'\\' as i8);
    let mut i = 0usize;
    while i + 64 <= len {
        let v0 = unsafe { _mm256_loadu_si256(ptr.add(i) as *const __m256i) };
        let v1 = unsafe { _mm256_loadu_si256(ptr.add(i + 32) as *const __m256i) };
        let m0 = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v0, bsv)) as u32;
        if m0 != 0 {
            return Some(i + m0.trailing_zeros() as usize);
        }
        let m1 = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v1, bsv)) as u32;
        if m1 != 0 {
            return Some(i + 32 + m1.trailing_zeros() as usize);
        }
        i += 64;
    }
    while i + 32 <= len {
        let v = unsafe { _mm256_loadu_si256(ptr.add(i) as *const __m256i) };
        let m = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, bsv)) as u32;
        if m != 0 {
            return Some(i + m.trailing_zeros() as usize);
        }
        i += 32;
    }
    let tail = unsafe { _mm256_loadu_si256(ptr.add(len - 32) as *const __m256i) };
    let m = _mm256_movemask_epi8(_mm256_cmpeq_epi8(tail, bsv)) as u32;
    (m != 0).then(|| len - 32 + m.trailing_zeros() as usize)
}

macro_rules! swar_find_byte {
    ($fn_name:ident, $long_fn:ident, $avx2_fn:ident, $doc:literal, |$word:ident| $zero_expr:expr, $scalar_pred:expr) => {
        #[inline(never)]
        fn $long_fn(ptr: *const u8, len: usize, mut i: usize) -> Option<usize> {
            #[cfg(all(
                any(target_arch = "x86_64", target_arch = "x86"),
                target_feature = "sse2"
            ))]
            if crate::detect::avx2() {
                return unsafe { $avx2_fn(ptr.add(i), len - i) }.map(|r| i + r);
            }
            while i + 8 <= len {
                let $word = u64::from_le(unsafe { (ptr.add(i) as *const u64).read_unaligned() });
                let z = $zero_expr;
                if z != 0 {
                    return Some(i + ((z.trailing_zeros() >> 3) as usize));
                }
                i += 8;
            }
            if len >= 8 {
                let $word =
                    u64::from_le(unsafe { (ptr.add(len - 8) as *const u64).read_unaligned() });
                let z = $zero_expr;
                return (z != 0).then(|| len - 8 + ((z.trailing_zeros() >> 3) as usize));
            }
            while i < len {
                if $scalar_pred(unsafe { *ptr.add(i) }) {
                    return Some(i);
                }
                i += 1;
            }
            None
        }

        #[doc = $doc]
        #[inline(always)]
        pub(crate) fn $fn_name(slice: &[u8]) -> Option<usize> {
            let (len, ptr, mut i) = (slice.len(), slice.as_ptr(), 0usize);
            if len >= 160 {
                while i < 32 {
                    let $word =
                        u64::from_le(unsafe { (ptr.add(i) as *const u64).read_unaligned() });
                    let z = $zero_expr;
                    if z != 0 {
                        return Some(i + ((z.trailing_zeros() >> 3) as usize));
                    }
                    i += 8;
                }
                return $long_fn(ptr, len, 32);
            }
            while i + 8 <= len {
                let $word = u64::from_le(unsafe { (ptr.add(i) as *const u64).read_unaligned() });
                let z = $zero_expr;
                if z != 0 {
                    return Some(i + ((z.trailing_zeros() >> 3) as usize));
                }
                i += 8;
            }
            if len >= 8 {
                let $word =
                    u64::from_le(unsafe { (ptr.add(len - 8) as *const u64).read_unaligned() });
                let z = $zero_expr;
                return (z != 0).then(|| len - 8 + ((z.trailing_zeros() >> 3) as usize));
            }
            while i < len {
                if $scalar_pred(slice[i]) {
                    return Some(i);
                }
                i += 1;
            }
            None
        }
    };
}
swar_find_byte!(
    find_ctrl_swar,
    find_ctrl_long,
    find_ctrl_avx2,
    "SWAR/AVX2 scan for the first byte `< 0x20` inside `slice`.",
    |word| word.wrapping_sub(0x2020_2020_2020_2020) & !word & 0x8080_8080_8080_8080,
    |b: u8| b < 0x20
);
swar_find_byte!(
    find_backslash_swar,
    find_backslash_long,
    find_backslash_avx2,
    "SWAR/AVX2 scan for the first `b'\\\\'` inside `slice`.",
    |word| {
        let eq = word ^ 0x5C5C_5C5C_5C5C_5C5C;
        eq.wrapping_sub(0x0101_0101_0101_0101) & !eq & 0x8080_8080_8080_8080
    },
    |b: u8| b == b'\\'
);
pub(crate) const SIMPLE_ESCAPE_LUT: [u8; 256] = {
    let mut t = [0u8; 256];
    t[b'"' as usize] = b'"';
    t[b'\\' as usize] = b'\\';
    t[b'/' as usize] = b'/';
    t[b'b' as usize] = 0x08;
    t[b'f' as usize] = 0x0C;
    t[b'n' as usize] = b'\n';
    t[b'r' as usize] = b'\r';
    t[b't' as usize] = b'\t';
    t
};
/// Parse 4 hex ASCII bytes starting at `p` using branchless SWAR.
///
/// # Safety
/// Caller must ensure `p..p.add(4)` is readable.
#[inline(always)]
pub(crate) unsafe fn parse_hex4_ptr(p: *const u8) -> Option<u32> {
    let w = u32::from_le(unsafe { (p as *const u32).read_unaligned() });
    if (w & 0x8080_8080) != 0 {
        return None;
    }
    let is_digit = !w.wrapping_add(0x4646_4646) & (w | 0x8080_8080).wrapping_sub(0x3030_3030);
    let wl = w | 0x2020_2020;
    let is_alpha = !wl.wrapping_add(0x1919_1919) & (wl | 0x8080_8080).wrapping_sub(0x6161_6161);
    if ((is_digit | is_alpha) & 0x8080_8080) != 0x8080_8080 {
        return None;
    }
    let nibs = (w & 0x0F0F_0F0F) + ((w & 0x4040_4040) >> 6).wrapping_mul(9);
    let r = nibs.swap_bytes();
    let t = r | (r >> 4);
    Some((t & 0xFF) | ((t >> 8) & 0xFF00))
}
#[inline(always)]
pub(crate) fn parse_hex4(bytes: &[u8]) -> Option<u32> {
    (bytes.len() >= 4)
        .then(|| unsafe { parse_hex4_ptr(bytes.as_ptr()) })
        .flatten()
}
/// Write a non-surrogate BMP code point (`0x0800..=0xFFFF`, non-surrogate) as 3 UTF-8 bytes via `u32` store.
///
/// # Safety
/// Caller must ensure `0x0800 <= cp <= 0xFFFF` and `dst` has space for at least 4 writable bytes.
#[inline(always)]
pub(crate) unsafe fn write_utf8_bmp3_ptr(dst: *mut u8, cp: u32) -> *mut u8 {
    let word =
        ((0xE0 | (cp >> 12)) | ((0x80 | ((cp >> 6) & 0x3F)) << 8) | ((0x80 | (cp & 0x3F)) << 16))
            .to_le();
    unsafe {
        dst.cast::<u32>().write_unaligned(word);
        dst.add(3)
    }
}
/// Write a valid scalar Unicode code point (`<= 0x10FFFF`, non-surrogate) as UTF-8 into `dst`.
///
/// # Safety
/// Caller must ensure `dst` has space for at least 4 writable bytes.
#[inline(always)]
pub(crate) unsafe fn write_utf8_ptr(dst: *mut u8, cp: u32) -> *mut u8 {
    unsafe {
        if cp < 0x80 {
            dst.write(cp as u8);
            dst.add(1)
        } else if cp < 0x800 {
            dst.write((0xC0 | (cp >> 6)) as u8);
            dst.add(1).write((0x80 | (cp & 0x3F)) as u8);
            dst.add(2)
        } else if cp < 0x10000 {
            write_utf8_bmp3_ptr(dst, cp)
        } else {
            dst.write((0xF0 | (cp >> 18)) as u8);
            dst.add(1).write((0x80 | ((cp >> 12) & 0x3F)) as u8);
            dst.add(2).write((0x80 | ((cp >> 6) & 0x3F)) as u8);
            dst.add(3).write((0x80 | (cp & 0x3F)) as u8);
            dst.add(4)
        }
    }
}
#[inline(always)]
fn parse_unicode_codepoint(
    bytes: &[u8],
    after_u: usize,
    end: usize,
) -> Result<(u32, usize), (usize, &'static str)> {
    let slash_pos = after_u.saturating_sub(2);
    if after_u + 4 > end {
        return Err((slash_pos, "Truncated unicode escape"));
    }
    let cp = parse_hex4(&bytes[after_u..end]).ok_or((slash_pos, "Invalid unicode escape"))?;
    if !(0xD800..=0xDFFF).contains(&cp) {
        return Ok((cp, after_u + 4));
    }
    if cp >= 0xDC00 {
        return Err((slash_pos, "Unpaired low surrogate"));
    }
    if after_u + 10 > end || bytes[after_u + 4] != b'\\' || bytes[after_u + 5] != b'u' {
        return Err((slash_pos, "Unpaired high surrogate"));
    }
    let lo = parse_hex4(&bytes[after_u + 6..end]).ok_or((slash_pos, "Invalid surrogate pair"))?;
    if !(0xDC00..=0xDFFF).contains(&lo) {
        return Err((slash_pos, "Invalid surrogate pair"));
    }
    Ok((
        0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00),
        after_u + 10,
    ))
}
/// # Safety
/// Caller must ensure `dst` has at least 4 writable bytes remaining.
#[inline(always)]
pub(crate) unsafe fn decode_unicode_escape_to_ptr(
    bytes: &[u8],
    after_u: usize,
    end: usize,
    dst: *mut u8,
) -> Result<(*mut u8, usize), (usize, &'static str)> {
    let (cp, next_pos) = parse_unicode_codepoint(bytes, after_u, end)?;
    Ok((unsafe { write_utf8_ptr(dst, cp) }, next_pos))
}
#[inline]
pub(crate) fn decode_unicode_escape(
    bytes: &[u8],
    after_u: usize,
    end: usize,
) -> Result<(char, usize), (usize, &'static str)> {
    let (cp, next_pos) = parse_unicode_codepoint(bytes, after_u, end)?;
    Ok((
        char::from_u32(cp).ok_or((after_u.saturating_sub(2), "Invalid surrogate pair"))?,
        next_pos,
    ))
}
#[inline(always)]
pub(crate) const fn decode_simple_escape(esc: u8) -> Option<u8> {
    let m = SIMPLE_ESCAPE_LUT[esc as usize];
    if m != 0 { Some(m) } else { None }
}
#[inline(always)]
fn scan_escapes_at(
    content: &[u8],
    content_start: usize,
    full: &[u8],
    check_ctrl: bool,
    mut i: usize,
    mut emit: impl FnMut(&[u8]),
) -> Result<(), JsonParseError> {
    let emit_clean =
        |from: usize, to: usize, emit: &mut dyn FnMut(&[u8])| -> Result<(), JsonParseError> {
            if check_ctrl && let Some(c) = find_ctrl_swar(&content[from..to]) {
                return Err(error_at_static(
                    full,
                    content_start + from + c,
                    "Unescaped control character in string",
                ));
            }
            if from < to {
                let valid = str::from_utf8(&content[from..to]).map_err(|_| {
                    error_at_static(full, content_start + from, "Invalid UTF-8 in string")
                })?;
                emit(valid.as_bytes());
            }
            Ok(())
        };
    let mut chunk_start = 0usize;
    while i < content.len() {
        emit_clean(chunk_start, i, &mut emit)?;
        let esc = *content
            .get(i + 1)
            .ok_or_else(|| error_at_static(full, content_start + i, "Unterminated escape"))?;
        if esc == b'u' {
            let (ch, next_i) = decode_unicode_escape(content, i + 2, content.len())
                .map_err(|(off, msg)| error_at_static(full, content_start + off, msg))?;
            emit(ch.encode_utf8(&mut [0u8; 4]).as_bytes());
            i = next_i;
        } else if let Some(mapped) = decode_simple_escape(esc) {
            emit(&[mapped]);
            i += 2;
        } else {
            return Err(error_at(
                full,
                content_start + i,
                format!("Invalid escape \\{}", esc as char),
            ));
        }
        chunk_start = i;
        i = find_backslash_swar(&content[chunk_start..]).map_or(content.len(), |r| chunk_start + r);
    }
    emit_clean(chunk_start, content.len(), &mut emit)
}
#[inline(always)]
pub(crate) fn scan_escapes(
    content: &[u8],
    content_start: usize,
    full: &[u8],
    check_ctrl: bool,
    emit: impl FnMut(&[u8]),
) -> Result<(), JsonParseError> {
    let first_bs = find_backslash_swar(content).unwrap_or(content.len());
    scan_escapes_at(content, content_start, full, check_ctrl, first_bs, emit)
}
pub(crate) fn decode_string(
    content: &[u8],
    content_start: usize,
    full: &[u8],
) -> Result<String, JsonParseError> {
    let Some(first_bs) = find_backslash_swar(content) else {
        if let Some(c) = find_ctrl_swar(content) {
            return Err(error_at_static(
                full,
                content_start + c,
                "Unescaped control character in string",
            ));
        }
        return str::from_utf8(content)
            .map(String::from)
            .map_err(|_| error_at_static(full, content_start, "Invalid UTF-8 in string"));
    };
    let mut out = Vec::with_capacity(content.len());
    scan_escapes_at(content, content_start, full, true, first_bs, |b| {
        out.extend_from_slice(b)
    })?;
    Ok(unsafe { String::from_utf8_unchecked(out) })
}
#[cold]
#[inline(never)]
pub(crate) fn error_at(bytes: &[u8], pos: usize, msg: impl Into<String>) -> JsonParseError {
    let (line, col) = line_col(bytes, pos);
    JsonParseError {
        message: msg.into(),
        line,
        col,
    }
}
#[inline]
pub(crate) fn count_newlines_fast(bytes: &[u8]) -> usize {
    let mut count = 0usize;
    let mut at = 0usize;
    while at + 8 <= bytes.len() {
        let w = u64::from_le(unsafe { (bytes.as_ptr().add(at) as *const u64).read_unaligned() })
            ^ 0x0A0A_0A0A_0A0A_0A0A;
        let z = w.wrapping_sub(0x0101_0101_0101_0101) & !w & 0x8080_8080_8080_8080;
        count += z.count_ones() as usize;
        at += 8;
    }
    while at < bytes.len() {
        count += usize::from(bytes[at] == b'\n');
        at += 1;
    }
    count
}

#[cold]
#[inline(never)]
pub(crate) fn unterminated_string_error(bytes: &[u8], index: &CompactIndex) -> JsonParseError {
    let open_pos = index
        .tokens
        .iter()
        .rev()
        .copied()
        .find(|&p| bytes.get(p as usize) == Some(&b'"'))
        .map_or(bytes.len(), |p| p as usize);
    error_at_static(bytes, open_pos, "Unterminated string")
}

#[cold]
#[inline(never)]
pub(crate) fn adjust_window_parse_error(mut err: JsonParseError, prefix: &[u8]) -> JsonParseError {
    if prefix.is_empty() || err.line == 0 {
        return err;
    }
    let prior_lines = count_newlines_fast(prefix);
    if err.line == 1 && prefix.last() != Some(&b'\n') {
        let line_start = prefix
            .iter()
            .rposition(|&b| b == b'\n')
            .map_or(0, |i| i + 1);
        let extra_cols = prefix[line_start..]
            .iter()
            .filter(|&&b| (b & 0xC0) != 0x80)
            .count();
        err.col = err.col.saturating_add(extra_cols);
    }
    err.line = err.line.saturating_add(prior_lines);
    err
}

#[cold]
#[inline(never)]
pub(crate) fn error_at_static(bytes: &[u8], pos: usize, msg: &'static str) -> JsonParseError {
    error_at(bytes, pos, msg)
}
pub(crate) fn line_col(bytes: &[u8], pos: usize) -> (usize, usize) {
    let head = &bytes[..pos.min(bytes.len())];
    let line_start = head.iter().rposition(|&b| b == b'\n').map_or(0, |i| i + 1);
    let line = 1 + count_newlines_fast(&head[..line_start]);
    let col = 1 + head[line_start..]
        .iter()
        .filter(|&&b| (b & 0xC0) != 0x80)
        .count();
    (line, col)
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::numparse::tests::parse_number_fast;
    #[cfg(feature = "dom")]
    use crate::parse;
    use crate::value::Number;
    #[cfg(feature = "dom")]
    use alloc::string::ToString;
    #[test]
    fn number_and_decode_string_invariants() {
        for (s, w) in [
            (&b"0"[..], Number::I64(0)),
            (b"42", Number::I64(42)),
            (b"9007199254740993", Number::I64(9007199254740993)),
            (b"-9223372036854775808", Number::I64(i64::MIN)),
            (b"18446744073709551615", Number::U64(u64::MAX)),
        ] {
            assert_eq!(parse_number_fast(s).unwrap(), w);
        }
        assert!(
            parse_number_fast(b"01").is_err()
                && parse_number_fast(b"-01").is_err()
                && parse_number_fast(b"1e400").is_err()
        );
        for (inp, want) in [
            ("hello world", "hello world"),
            ("hello\\nworld", "hello\nworld"),
            ("\\uD83D\\uDE00", "\u{1F600}"),
        ] {
            assert_eq!(
                decode_string(inp.as_bytes(), 0, inp.as_bytes()).unwrap(),
                want
            );
        }
    }
    #[cfg(feature = "dom")]
    #[test]
    fn parse_interning_and_unicode_errors() {
        assert_eq!(
            parse(r#"{"abc":1}"#).unwrap().strings(),
            &["abc".to_string()]
        );
        assert_eq!(
            parse(r#"{"a\"b":1}"#).unwrap().strings(),
            &[r#"a"b"#.to_string()]
        );
        assert!(parse(r#""\u+041""#).is_err() && parse(r#""\uD83D\u+C00""#).is_err());
    }
}
