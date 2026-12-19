// SPDX-License-Identifier: Apache-2.0

//! Opt-in JSONC (JSON with Comments and Trailing Commas) normalization, surgical
//! comment-preserving editing, and RFC 7396 JSON Merge Patch.
//!
//! Strips an optional UTF-8 BOM (`\u{feff}`), `//` line comments, `/* ... */`
//! block comments, and trailing commas before `}` or `]` by replacing them with
//! ASCII spaces while preserving `\n` and `\r` bytes. Because byte offsets and
//! line numbers stay identical, any syntax error reported by the downstream
//! RFC 8259 parser ([`crate::parse_tape`], [`crate::LazyOndemand`],
//! [`crate::TokenOndemand`], `parse`, [`crate::minify()`]) still points
//! to the exact line and column in the original JSONC source.
//!
//! ```rust
//! use tanukijson::{
//!     JsonParseError, merge_patch_json, parse_tape, set_jsonc_field, strip_jsonc,
//! };
//!
//! let src = "// user config\n{\n  \"width\": 700, /* px */\n  \"tags\": [\"a\", \"b\",],\n}\n";
//! let plain = strip_jsonc(src)?;
//! let tape = parse_tape(&plain)?;
//! assert_eq!(tape.root().get("width").and_then(|v| v.as_i64()), Some(700));
//!
//! // Surgical update preserves comments and formatting verbatim:
//! let edited = set_jsonc_field(src, "width", "1024")?;
//! assert!(edited.contains("// user config") && edited.contains("\"width\": 1024, /* px */"));
//!
//! // RFC 7396 JSON Merge Patch (accepts JSON or JSONC on both inputs):
//! let merged = merge_patch_json(src, r#"{"width": 1920, "tags": null, "dark": true}"#)?;
//! assert_eq!(merged, r#"{"width":1920,"dark":true}"#);
//! # Ok::<(), JsonParseError>(())
//! ```

use crate::parser::JsonParseError;
use crate::tape::{TapeNode, TapeValue, parse_tape};
use crate::value::escape_json_string;
use crate::writer::JsonWriter;
use alloc::{borrow::Cow, string::String, vec::Vec};

#[inline(always)]
fn swar_has_zero_le(x: u64) -> u64 {
    x.wrapping_sub(0x0101_0101_0101_0101) & !x & 0x8080_8080_8080_8080
}

/// Find offset of first `"` (`0x22`), `\` (`0x5C`), or `\n` (`0x0A`) inside a JSON string.
#[inline]
fn find_str_stop_swar(bytes: &[u8]) -> Option<usize> {
    let mut at = 0usize;
    while at + 8 <= bytes.len() {
        let w = u64::from_le(unsafe { (bytes.as_ptr().add(at) as *const u64).read_unaligned() });
        let m = swar_has_zero_le(w ^ 0x2222_2222_2222_2222)
            | swar_has_zero_le(w ^ 0x5C5C_5C5C_5C5C_5C5C)
            | swar_has_zero_le(w ^ 0x0A0A_0A0A_0A0A_0A0A);
        if m != 0 {
            return Some(at + (m.trailing_zeros() >> 3) as usize);
        }
        at += 8;
    }
    while at < bytes.len() {
        let b = bytes[at];
        if b == b'"' || b == b'\\' || b == b'\n' {
            return Some(at);
        }
        at += 1;
    }
    None
}

/// Find offset of first `\n` (`0x0A`) or `\r` (`0x0D`) inside a `//` line comment.
#[inline]
fn find_crlf_swar(bytes: &[u8]) -> Option<usize> {
    let mut at = 0usize;
    while at + 8 <= bytes.len() {
        let w = u64::from_le(unsafe { (bytes.as_ptr().add(at) as *const u64).read_unaligned() });
        let m = swar_has_zero_le(w ^ 0x0A0A_0A0A_0A0A_0A0A)
            | swar_has_zero_le(w ^ 0x0D0D_0D0D_0D0D_0D0D);
        if m != 0 {
            return Some(at + (m.trailing_zeros() >> 3) as usize);
        }
        at += 8;
    }
    while at < bytes.len() {
        let b = bytes[at];
        if b == b'\n' || b == b'\r' {
            return Some(at);
        }
        at += 1;
    }
    None
}

crate::x86_sse2! {
mod x86_jsonc {
    use super::*;
    use crate::x86_arch::*;

    /// Whole-pass AVX2 + BMI1/BMI2/LZCNT/POPCNT JSONC stripper with hoisted vector constants
    /// and inlined 32-byte outer/string/comment scans (zero per-chunk `vzeroupper` transitions).
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
    pub(super) unsafe fn strip_jsonc_avx2(buf: &mut [u8]) -> Result<(), JsonParseError> {
        let len = buf.len();
        let mut i = 0usize;
        let mut line: usize = 1;
        let mut col: usize = 1;

        if len >= 3 && buf[0] == 0xEF && buf[1] == 0xBB && buf[2] == 0xBF {
            buf[0] = b' ';
            buf[1] = b' ';
            buf[2] = b' ';
            i = 3;
        }

        let v_slash = _mm256_set1_epi8(b'/' as i8);
        let v_quote = _mm256_set1_epi8(b'"' as i8);
        let v_bslash = _mm256_set1_epi8(b'\\' as i8);
        let v_rbrace = _mm256_set1_epi8(b'}' as i8);
        let v_rbrack = _mm256_set1_epi8(b']' as i8);
        let v_comma = _mm256_set1_epi8(b',' as i8);
        let v_nl = _mm256_set1_epi8(b'\n' as i8);
        let v_sp = _mm256_set1_epi8(b' ' as i8);
        let v_tab = _mm256_set1_epi8(b'\t' as i8);
        let v_cr = _mm256_set1_epi8(b'\r' as i8);

        let mut prev_sig: Option<u8> = None;
        let mut last_sig: Option<(usize, u8)> = None;

        while i < len {
            while i + 32 <= len {
                // SAFETY: `i + 32 <= len`.
                let v = unsafe { _mm256_loadu_si256(buf.as_ptr().add(i) as *const __m256i) };
                let stop = _mm256_or_si256(
                    _mm256_or_si256(_mm256_cmpeq_epi8(v, v_slash), _mm256_cmpeq_epi8(v, v_quote)),
                    _mm256_or_si256(
                        _mm256_or_si256(
                            _mm256_cmpeq_epi8(v, v_rbrace),
                            _mm256_cmpeq_epi8(v, v_rbrack),
                        ),
                        _mm256_or_si256(
                            _mm256_cmpeq_epi8(v, v_comma),
                            _mm256_cmpeq_epi8(v, v_nl),
                        ),
                    ),
                );
                let ws = _mm256_or_si256(
                    _mm256_cmpeq_epi8(v, v_sp),
                    _mm256_or_si256(_mm256_cmpeq_epi8(v, v_tab), _mm256_cmpeq_epi8(v, v_cr)),
                );
                let stop_mask = _mm256_movemask_epi8(stop) as u32;
                let ws_mask = _mm256_movemask_epi8(ws) as u32;
                if stop_mask == 0 {
                    advance_clean_mask32(buf, i, 32, ws_mask, &mut prev_sig, &mut last_sig);
                    i += 32;
                    col += 32;
                    continue;
                }
                let first_stop = stop_mask.trailing_zeros() as usize;
                if first_stop > 0 {
                    advance_clean_mask32(buf, i, first_stop, ws_mask, &mut prev_sig, &mut last_sig);
                    i += first_stop;
                    col += first_stop;
                }
                break;
            }
            if i >= len {
                break;
            }

            let b = buf[i];
            match b {
                b' ' | b'\t' | b'\r' => {
                    i += 1;
                    col += 1;
                }
                b'\n' => {
                    i += 1;
                    line += 1;
                    col = 1;
                }
                b'"' => {
                    let start = i;
                    i += 1;
                    col += 1;
                    while i < len {
                        let mut found = None;
                        let mut at = i;
                        while at + 32 <= len {
                            // SAFETY: `at + 32 <= len`.
                            let v = unsafe {
                                _mm256_loadu_si256(buf.as_ptr().add(at) as *const __m256i)
                            };
                            let m = _mm256_movemask_epi8(_mm256_or_si256(
                                _mm256_cmpeq_epi8(v, v_quote),
                                _mm256_or_si256(
                                    _mm256_cmpeq_epi8(v, v_bslash),
                                    _mm256_cmpeq_epi8(v, v_nl),
                                ),
                            )) as u32;
                            if m != 0 {
                                found = Some(at + m.trailing_zeros() as usize);
                                break;
                            }
                            at += 32;
                        }
                        let stop_pos = match found {
                            Some(p) => Some(p),
                            None => find_str_stop_swar(&buf[at..]).map(|p| at + p),
                        };
                        if let Some(pos) = stop_pos {
                            col += pos - i;
                            i = pos;
                            let sb = buf[i];
                            if sb == b'\\' {
                                i += 1;
                                col += 1;
                                if i < len {
                                    if buf[i] == b'\n' {
                                        line += 1;
                                        col = 1;
                                    } else {
                                        col += 1;
                                    }
                                    i += 1;
                                }
                            } else if sb == b'"' {
                                i += 1;
                                col += 1;
                                break;
                            } else {
                                i += 1;
                                line += 1;
                                col = 1;
                            }
                        } else {
                            col += len - i;
                            i = len;
                            break;
                        }
                    }
                    prev_sig = last_sig.map(|(_, ch)| ch);
                    last_sig = Some((start, b'"'));
                }
                b'/' if i + 1 < len && buf[i + 1] == b'/' => {
                    let mut at = i + 2;
                    let mut end_pos = None;
                    while at + 32 <= len {
                        // SAFETY: `at + 32 <= len`.
                        let v = unsafe {
                            _mm256_loadu_si256(buf.as_ptr().add(at) as *const __m256i)
                        };
                        let m = _mm256_movemask_epi8(_mm256_or_si256(
                            _mm256_cmpeq_epi8(v, v_nl),
                            _mm256_cmpeq_epi8(v, v_cr),
                        )) as u32;
                        if m != 0 {
                            end_pos = Some(at + m.trailing_zeros() as usize);
                            break;
                        }
                        at += 32;
                    }
                    let stop = match end_pos {
                        Some(p) => p,
                        None => find_crlf_swar(&buf[at..]).map_or(len, |p| at + p),
                    };
                    let span = stop - i;
                    buf[i..stop].fill(b' ');
                    i = stop;
                    col += span;
                }
                b'/' if i + 1 < len && buf[i + 1] == b'*' => {
                    let open_line = line;
                    let open_col = col;
                    buf[i] = b' ';
                    buf[i + 1] = b' ';
                    i += 2;
                    col += 2;
                    let mut closed = false;
                    while i < len {
                        if buf[i] == b'*' && i + 1 < len && buf[i + 1] == b'/' {
                            buf[i] = b' ';
                            buf[i + 1] = b' ';
                            i += 2;
                            col += 2;
                            closed = true;
                            break;
                        }
                        if buf[i] == b'\n' {
                            line += 1;
                            col = 1;
                        } else {
                            if buf[i] != b'\r' {
                                buf[i] = b' ';
                            }
                            col += 1;
                        }
                        i += 1;
                    }
                    if !closed {
                        return Err(JsonParseError {
                            message: String::from("unterminated block comment"),
                            line: open_line,
                            col: open_col,
                        });
                    }
                }
                b'}' | b']' => {
                    if let Some((comma_idx, b',')) = last_sig
                        && !matches!(prev_sig, None | Some(b'{' | b'[' | b',' | b':'))
                    {
                        buf[comma_idx] = b' ';
                    }
                    prev_sig = last_sig.map(|(_, ch)| ch);
                    last_sig = Some((i, b));
                    i += 1;
                    col += 1;
                }
                _ => {
                    prev_sig = last_sig.map(|(_, ch)| ch);
                    last_sig = Some((i, b));
                    i += 1;
                    col += 1;
                }
            }
        }

        Ok(())
    }
}
}

/// Update `(prev_sig, last_sig)` across `count` non-stop bytes `buf[base..base + count]`
/// given `ws_mask` (bit `k == 1` iff `buf[base + k]` is `' ' | '\t' | '\r'`).
#[allow(dead_code)]
#[inline(always)]
fn advance_clean_mask32(
    buf: &[u8],
    base: usize,
    count: usize,
    ws_mask: u32,
    prev_sig: &mut Option<u8>,
    last_sig: &mut Option<(usize, u8)>,
) {
    let valid_mask = if count == 32 {
        u32::MAX
    } else {
        (1u32 << count) - 1
    };
    let non_ws = (!ws_mask) & valid_mask;
    if non_ws != 0 {
        let last_rel = 31 - (non_ws.leading_zeros() as usize);
        let rem = non_ws & !(1u32 << last_rel);
        *prev_sig = if rem != 0 {
            let prev_rel = 31 - (rem.leading_zeros() as usize);
            Some(buf[base + prev_rel])
        } else {
            last_sig.map(|(_, ch)| ch)
        };
        *last_sig = Some((base + last_rel, buf[base + last_rel]));
    }
}

/// Strip JSONC comments, optional leading UTF-8 BOM, and trailing commas from
/// `buf` in place by overwriting them with ASCII spaces (`b' '`).
///
/// Newlines (`\n` and `\r`) inside comments are preserved so downstream parser
/// line/column diagnostics and byte offsets match the original input.
///
/// Invalid comma sequences such as `{,}`, `[,]`, `[1,,]`, and `{"a": ,}` are
/// intentionally left intact so the JSON parser rejects them.
///
/// Returns `Err(JsonParseError)` if a `/*` block comment is not closed before
/// EOF, pointing to the 1-based line and column where the comment opened.
pub fn strip_jsonc_in_place(buf: &mut [u8]) -> Result<(), JsonParseError> {
    #[cfg(all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ))]
    if buf.len() >= 32 && crate::detect::avx2() && crate::detect::bmi2_popcnt() {
        // SAFETY: runtime CPUID verified AVX2 + BMI1 + BMI2 + LZCNT + POPCNT.
        return unsafe { x86_jsonc::strip_jsonc_avx2(buf) };
    }
    strip_jsonc_scalar(buf)
}

fn strip_jsonc_scalar(buf: &mut [u8]) -> Result<(), JsonParseError> {
    let len = buf.len();
    let mut i = 0;
    let mut line: usize = 1;
    let mut col: usize = 1;

    if len >= 3 && buf[0] == 0xEF && buf[1] == 0xBB && buf[2] == 0xBF {
        buf[0] = b' ';
        buf[1] = b' ';
        buf[2] = b' ';
        i = 3;
    }

    let mut prev_sig: Option<u8> = None;
    let mut last_sig: Option<(usize, u8)> = None;

    while i < len {
        let b = buf[i];
        match b {
            b' ' | b'\t' | b'\r' => {
                i += 1;
                col += 1;
            }
            b'\n' => {
                i += 1;
                line += 1;
                col = 1;
            }
            b'"' => {
                let start = i;
                i += 1;
                col += 1;
                while i < len {
                    if let Some(rel) = find_str_stop_swar(&buf[i..]) {
                        i += rel;
                        col += rel;
                        let sb = buf[i];
                        if sb == b'\\' {
                            i += 1;
                            col += 1;
                            if i < len {
                                if buf[i] == b'\n' {
                                    line += 1;
                                    col = 1;
                                } else {
                                    col += 1;
                                }
                                i += 1;
                            }
                        } else if sb == b'"' {
                            i += 1;
                            col += 1;
                            break;
                        } else {
                            // `sb == b'\n'`
                            i += 1;
                            line += 1;
                            col = 1;
                        }
                    } else {
                        col += len - i;
                        i = len;
                        break;
                    }
                }
                prev_sig = last_sig.map(|(_, ch)| ch);
                last_sig = Some((start, b'"'));
            }
            b'/' if i + 1 < len && buf[i + 1] == b'/' => {
                let span = match find_crlf_swar(&buf[i + 2..]) {
                    Some(rel) => 2 + rel,
                    None => len - i,
                };
                buf[i..i + span].fill(b' ');
                i += span;
                col += span;
            }
            b'/' if i + 1 < len && buf[i + 1] == b'*' => {
                let open_line = line;
                let open_col = col;
                buf[i] = b' ';
                buf[i + 1] = b' ';
                i += 2;
                col += 2;
                let mut closed = false;
                while i < len {
                    if buf[i] == b'*' && i + 1 < len && buf[i + 1] == b'/' {
                        buf[i] = b' ';
                        buf[i + 1] = b' ';
                        i += 2;
                        col += 2;
                        closed = true;
                        break;
                    }
                    if buf[i] == b'\n' {
                        line += 1;
                        col = 1;
                    } else {
                        if buf[i] != b'\r' {
                            buf[i] = b' ';
                        }
                        col += 1;
                    }
                    i += 1;
                }
                if !closed {
                    return Err(JsonParseError {
                        message: String::from("unterminated block comment"),
                        line: open_line,
                        col: open_col,
                    });
                }
            }
            b'}' | b']' => {
                if let Some((comma_idx, b',')) = last_sig
                    && !matches!(prev_sig, None | Some(b'{' | b'[' | b',' | b':'))
                {
                    buf[comma_idx] = b' ';
                }
                prev_sig = last_sig.map(|(_, ch)| ch);
                last_sig = Some((i, b));
                i += 1;
                col += 1;
            }
            _ => {
                prev_sig = last_sig.map(|(_, ch)| ch);
                last_sig = Some((i, b));
                i += 1;
                col += 1;
            }
        }
    }

    Ok(())
}

/// Strip JSONC comments, optional UTF-8 BOM, and trailing commas from `s` in
/// place without allocating.
#[inline]
pub fn strip_jsonc_str_in_place(s: &mut str) -> Result<(), JsonParseError> {
    // SAFETY: `s` is valid UTF-8 on entry, and `strip_jsonc_in_place` only
    // overwrites the complete 3-byte UTF-8 BOM, complete `//` and `/* ... */`
    // comment spans bounded by ASCII delimiters/newlines/EOF, and single ASCII
    // `,` bytes with ASCII spaces (`b' '`), preserving UTF-8 validity even on
    // error.
    unsafe { strip_jsonc_in_place(s.as_bytes_mut()) }
}

/// Normalize JSONC `src` into reusable buffer `out` as standard RFC 8259 JSON.
#[inline]
pub fn strip_jsonc_into(src: &str, out: &mut String) -> Result<(), JsonParseError> {
    out.clear();
    out.push_str(src);
    strip_jsonc_str_in_place(out)
}

/// Normalize JSONC `src` into a newly allocated RFC 8259 JSON `String`.
#[inline]
pub fn strip_jsonc(src: &str) -> Result<String, JsonParseError> {
    let mut out = String::with_capacity(src.len());
    strip_jsonc_into(src, &mut out)?;
    Ok(out)
}

/// Strip JSONC in place on `buf` and parse it directly into a borrowed
/// [`crate::Tape`] without allocating a second copy of the input.
pub fn parse_tape_jsonc_in_place<'a>(buf: &'a mut [u8]) -> Result<crate::Tape<'a>, JsonParseError> {
    strip_jsonc_in_place(buf)?;
    let s = core::str::from_utf8(buf).map_err(|_| JsonParseError {
        message: String::from("invalid UTF-8"),
        line: 1,
        col: 1,
    })?;
    crate::parse_tape(s)
}

/// Source format detected by automatic JSON / JSONC routing (`parse_*_auto*`, `AdaptiveQuery`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AutoFormat {
    /// Standard RFC 8259 JSON (zero normalization overhead).
    #[default]
    Json,
    /// JSONC (UTF-8 BOM, `//` or `/* */` comments, or trailing commas) normalized automatically.
    Jsonc,
}

/// Fast O(1) prefix check returning `true` when `bytes` begins with a UTF-8 BOM or a `/`
/// comment after leading ASCII whitespace.
#[inline(always)]
pub fn has_leading_jsonc(bytes: &[u8]) -> bool {
    if bytes.len() >= 3 && bytes[0] == 0xEF && bytes[1] == 0xBB && bytes[2] == 0xBF {
        return true;
    }
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b' ' | b'\t' | b'\n' | b'\r' => i += 1,
            b'/' => return true,
            _ => return false,
        }
    }
    false
}

/// Scan `bytes` outside JSON string literals for JSONC features (BOM, `//`, `/*`, or
/// trailing commas `,}` / `,]`). Used on cold error paths before falling back to JSONC.
pub fn is_jsonc_candidate(bytes: &[u8]) -> bool {
    if has_leading_jsonc(bytes) {
        return true;
    }
    let mut i = 0usize;
    let mut last_sig = 0u8;
    while i < bytes.len() {
        let b = bytes[i];
        match b {
            b' ' | b'\t' | b'\n' | b'\r' => i += 1,
            b'"' => {
                i += 1;
                while i < bytes.len() {
                    let Some(rel) = find_str_stop_swar(&bytes[i..]) else {
                        return false;
                    };
                    i += rel;
                    match bytes[i] {
                        b'\\' => i += 2,
                        _ => {
                            i += 1;
                            break;
                        }
                    }
                }
                last_sig = b'"';
            }
            b'/' if i + 1 < bytes.len() && (bytes[i + 1] == b'/' || bytes[i + 1] == b'*') => {
                return true;
            }
            b'}' | b']' if last_sig == b',' => return true,
            _ => {
                last_sig = b;
                i += 1;
            }
        }
    }
    false
}

/// Speculatively parse `buf` as RFC 8259 [`crate::Tape`] with zero overhead on plain JSON,
/// automatically stripping JSONC in place and re-parsing when comments/BOM/trailing commas exist.
pub fn parse_tape_auto_in_place<'a>(
    buf: &'a mut [u8],
    scratch: &mut crate::ParserScratch,
    tape: &mut crate::Tape<'a>,
) -> Result<AutoFormat, JsonParseError> {
    if !has_leading_jsonc(buf) {
        let ptr: *const [u8] = buf;
        // SAFETY: if `parse_tape_bytes_into` returns `Ok(())`, we return immediately keeping `'a`;
        // if it returns `Err`, we clear `tape` before mutating `buf` for JSONC normalization.
        match unsafe { crate::parse_tape_bytes_into(&*ptr, scratch, tape) } {
            Ok(()) => return Ok(AutoFormat::Json),
            Err(e) => {
                tape.clear();
                if !is_jsonc_candidate(buf) {
                    return Err(e);
                }
            }
        }
    }
    strip_jsonc_in_place(buf)?;
    crate::parse_tape_bytes_into(buf, scratch, tape)?;
    Ok(AutoFormat::Jsonc)
}

/// Speculatively parse `bytes` into an owned [`crate::FlatArena`] with zero overhead on plain JSON,
/// falling back to JSONC normalization when comments, UTF-8 BOM, or trailing commas are present.
pub fn parse_flat_auto_bytes_into(
    bytes: &[u8],
    scratch: &mut crate::ParserScratch,
    flat: &mut crate::FlatArena,
) -> Result<AutoFormat, JsonParseError> {
    if !has_leading_jsonc(bytes) {
        match crate::parse_flat_bytes_into(bytes, scratch, flat) {
            Ok(()) => return Ok(AutoFormat::Json),
            Err(e) if !is_jsonc_candidate(bytes) => return Err(e),
            Err(_) => {}
        }
    }
    let _ = crate::utf8::validate_utf8_str(bytes)?;
    let mut owned = bytes.to_vec();
    strip_jsonc_in_place(&mut owned)?;
    crate::parse_flat_bytes_into(&owned, scratch, flat)?;
    Ok(AutoFormat::Jsonc)
}

/// Parse `src` as RFC 8259 JSON or JSONC into an owned [`crate::FlatArena`].
pub fn parse_flat_auto(src: &str) -> Result<(crate::FlatArena, AutoFormat), JsonParseError> {
    let mut flat = crate::FlatArena::new();
    let fmt = crate::pool::with_tls_scratch(|scratch| {
        parse_flat_auto_bytes_into(src.as_bytes(), scratch, &mut flat)
    })?;
    Ok((flat, fmt))
}

/// Parse `src` as RFC 8259 JSON or JSONC into an owned [`crate::Arena`], with zero overhead on plain JSON.
#[cfg(feature = "dom")]
#[cfg_attr(docsrs, doc(cfg(feature = "dom")))]
pub fn parse_auto(src: &str) -> Result<crate::Arena, JsonParseError> {
    if has_leading_jsonc(src.as_bytes()) {
        return parse_jsonc(src);
    }
    match crate::parse(src) {
        Ok(arena) => Ok(arena),
        Err(_e) if is_jsonc_candidate(src.as_bytes()) => parse_jsonc(src),
        Err(e) => Err(e),
    }
}

/// Validate UTF-8 and parse `bytes` as RFC 8259 JSON or JSONC into an owned [`crate::Arena`].
#[cfg(feature = "dom")]
#[cfg_attr(docsrs, doc(cfg(feature = "dom")))]
pub fn parse_auto_bytes(bytes: &[u8]) -> Result<crate::Arena, JsonParseError> {
    let s = crate::utf8::validate_utf8_str(bytes)?;
    parse_auto(s)
}

/// Strip JSONC from `src` and parse it into an owned [`crate::Arena`].
#[cfg(feature = "dom")]
#[cfg_attr(docsrs, doc(cfg(feature = "dom")))]
pub fn parse_jsonc(src: &str) -> Result<crate::Arena, JsonParseError> {
    let plain = strip_jsonc(src)?;
    crate::parse(&plain)
}

// ---------------------------------------------------------------------------
// Surgical comment-preserving top-level JSONC field editing
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct TopProp {
    key_start: usize,
    key_end: usize,
    val_start: usize,
    val_end: usize,
    comma_pos: Option<usize>,
}

struct TopObjectScan {
    open_brace: usize,
    close_brace: usize,
    props: Vec<TopProp>,
}

#[inline]
fn skip_plain_ws(b: &[u8], mut i: usize) -> usize {
    while i < b.len() && matches!(b[i], b' ' | b'\t' | b'\n' | b'\r') {
        i += 1;
    }
    i
}

#[inline]
fn skip_plain_string(b: &[u8], mut i: usize) -> usize {
    debug_assert_eq!(b[i], b'"');
    i += 1;
    while i < b.len() {
        match b[i] {
            b'\\' => i += 2,
            b'"' => return i + 1,
            _ => i += 1,
        }
    }
    b.len()
}

fn skip_plain_value(b: &[u8], mut i: usize) -> usize {
    match b[i] {
        b'"' => skip_plain_string(b, i),
        b'{' | b'[' => {
            let mut depth = 1usize;
            i += 1;
            while i < b.len() && depth > 0 {
                match b[i] {
                    b'"' => i = skip_plain_string(b, i),
                    b'{' | b'[' => {
                        depth += 1;
                        i += 1;
                    }
                    b'}' | b']' => {
                        depth -= 1;
                        i += 1;
                    }
                    _ => i += 1,
                }
            }
            i
        }
        _ => {
            while i < b.len() && !matches!(b[i], b' ' | b'\t' | b'\n' | b'\r' | b',' | b'}' | b']')
            {
                i += 1;
            }
            i
        }
    }
}

/// Find a trailing comma in `src[start..end]` outside JSONC comments.
fn find_jsonc_comma_between(src: &[u8], mut i: usize, end: usize) -> Option<usize> {
    while i < end {
        match src[i] {
            b' ' | b'\t' | b'\r' | b'\n' => i += 1,
            b',' => return Some(i),
            b'/' if i + 1 < end && src[i + 1] == b'/' => {
                i += 2;
                while i < end && src[i] != b'\n' {
                    i += 1;
                }
            }
            b'/' if i + 1 < end && src[i + 1] == b'*' => {
                i += 2;
                while i + 1 < end && !(src[i] == b'*' && src[i + 1] == b'/') {
                    i += 1;
                }
                i = (i + 2).min(end);
            }
            _ => return None,
        }
    }
    None
}

fn decode_quoted_key(raw_quoted: &str) -> Option<Cow<'_, str>> {
    if raw_quoted.len() < 2 {
        return None;
    }
    let inner = &raw_quoted[1..raw_quoted.len() - 1];
    if !inner.as_bytes().contains(&b'\\') {
        return Some(Cow::Borrowed(inner));
    }
    let tape = parse_tape(raw_quoted).ok()?;
    tape.root().as_str().map(|s| Cow::Owned(String::from(s)))
}

fn scan_top_level_object(src: &str) -> Result<TopObjectScan, JsonParseError> {
    let plain = strip_jsonc(src)?;
    let _ = parse_tape(&plain)?;
    let pb = plain.as_bytes();
    let sb = src.as_bytes();
    let open_brace = skip_plain_ws(pb, 0);
    if open_brace >= pb.len() || pb[open_brace] != b'{' {
        return Err(JsonParseError {
            message: String::from("top-level JSONC document must be an object"),
            line: 1,
            col: 1,
        });
    }

    let mut props = Vec::new();
    let mut i = skip_plain_ws(pb, open_brace + 1);
    while i < pb.len() && pb[i] != b'}' {
        let key_start = i;
        let key_end = skip_plain_string(pb, key_start);
        i = skip_plain_ws(pb, key_end);
        debug_assert_eq!(pb[i], b':');
        let val_start = skip_plain_ws(pb, i + 1);
        let val_end = skip_plain_value(pb, val_start);
        i = skip_plain_ws(pb, val_end);
        let comma_pos = if i < pb.len() && pb[i] == b',' {
            let c = i;
            i = skip_plain_ws(pb, i + 1);
            Some(c)
        } else {
            find_jsonc_comma_between(sb, val_end, i)
        };
        props.push(TopProp {
            key_start,
            key_end,
            val_start,
            val_end,
            comma_pos,
        });
    }
    let close_brace = i;
    Ok(TopObjectScan {
        open_brace,
        close_brace,
        props,
    })
}

fn validate_raw_jsonc_value(raw_json_value: &str) -> Result<&str, JsonParseError> {
    let trimmed = raw_json_value.trim();
    let plain = strip_jsonc(trimmed)?;
    let _ = parse_tape(&plain)?;
    Ok(trimmed)
}

#[inline]
fn line_indent_before(bytes: &[u8], pos: usize) -> Option<&str> {
    let mut ls = pos;
    while ls > 0 && bytes[ls - 1] != b'\n' {
        ls -= 1;
    }
    let slice = &bytes[ls..pos];
    if slice.iter().all(|&b| b == b' ' || b == b'\t') {
        core::str::from_utf8(slice).ok()
    } else {
        None
    }
}

/// Surgically insert or update a top-level field `key` in JSONC object `src`
/// with `raw_json_value`, preserving existing comments, UTF-8 BOM, trailing
/// commas, and surrounding formatting byte-for-byte.
///
/// Both `src` and `raw_json_value` are validated as syntactically valid JSONC.
pub fn set_jsonc_field(
    src: &str,
    key: &str,
    raw_json_value: &str,
) -> Result<String, JsonParseError> {
    let val = validate_raw_jsonc_value(raw_json_value)?;
    let scan = scan_top_level_object(src)?;
    let sb = src.as_bytes();

    if let Some(prop) = scan
        .props
        .iter()
        .rev()
        .find(|p| decode_quoted_key(&src[p.key_start..p.key_end]).as_deref() == Some(key))
    {
        let mut out =
            String::with_capacity(src.len() - (prop.val_end - prop.val_start) + val.len());
        out.push_str(&src[..prop.val_start]);
        out.push_str(val);
        out.push_str(&src[prop.val_end..]);
        return Ok(out);
    }

    let escaped_key = escape_json_string(key);
    let nl = if src.contains("\r\n") { "\r\n" } else { "\n" };

    if let Some(last) = scan.props.last() {
        let multiline = src[scan.open_brace..=scan.close_brace].contains('\n');
        let mut out = String::with_capacity(src.len() + escaped_key.len() + val.len() + 16);
        if multiline {
            let prop_indent = line_indent_before(sb, last.key_start).unwrap_or("  ");
            let mut close_line_start = scan.close_brace;
            while close_line_start > last.val_end && sb[close_line_start - 1] != b'\n' {
                if !matches!(sb[close_line_start - 1], b' ' | b'\t') {
                    break;
                }
                close_line_start -= 1;
            }
            if last.comma_pos.is_some() {
                out.push_str(&src[..close_line_start]);
            } else {
                out.push_str(&src[..last.val_end]);
                out.push(',');
                out.push_str(&src[last.val_end..close_line_start]);
            }
            if !out.ends_with('\n') {
                out.push_str(nl);
            }
            out.push_str(prop_indent);
            out.push('"');
            out.push_str(&escaped_key);
            out.push_str("\": ");
            out.push_str(val);
            out.push_str(nl);
            out.push_str(&src[close_line_start..]);
        } else {
            if last.comma_pos.is_some() {
                out.push_str(&src[..scan.close_brace]);
            } else {
                out.push_str(&src[..last.val_end]);
                out.push(',');
                out.push_str(&src[last.val_end..scan.close_brace]);
            }
            if !out.ends_with(' ') && !out.ends_with('{') {
                out.push(' ');
            }
            out.push('"');
            out.push_str(&escaped_key);
            out.push_str("\": ");
            out.push_str(val);
            out.push_str(&src[scan.close_brace..]);
        }
        Ok(out)
    } else {
        let inner = &src[scan.open_brace + 1..scan.close_brace];
        let has_inner_comments = inner.contains('/');
        let multiline = inner.contains('\n') || has_inner_comments;
        let mut out = String::with_capacity(src.len() + escaped_key.len() + val.len() + 16);
        if multiline {
            let base_indent = line_indent_before(sb, scan.close_brace).unwrap_or("");
            let mut close_line_start = scan.close_brace;
            while close_line_start > scan.open_brace + 1
                && matches!(sb[close_line_start - 1], b' ' | b'\t')
            {
                close_line_start -= 1;
            }
            out.push_str(&src[..close_line_start]);
            if !out.ends_with('\n') {
                out.push_str(nl);
            }
            out.push_str(base_indent);
            out.push_str("  \"");
            out.push_str(&escaped_key);
            out.push_str("\": ");
            out.push_str(val);
            out.push_str(nl);
            out.push_str(&src[close_line_start..]);
        } else {
            out.push_str(&src[..scan.open_brace + 1]);
            out.push('"');
            out.push_str(&escaped_key);
            out.push_str("\": ");
            out.push_str(val);
            out.push_str(&src[scan.close_brace..]);
        }
        Ok(out)
    }
}

/// Check whether `bytes[start..limit]` consists only of horizontal whitespace
/// (and optionally a trailing `// ...` comment up to the first `\r` or `\n`),
/// returning the index right past that line's `\n` (or `\r\n`) when removable as a whole line.
fn whole_line_end(bytes: &[u8], mut i: usize, limit: usize) -> Option<usize> {
    while i < limit && matches!(bytes[i], b' ' | b'\t') {
        i += 1;
    }
    if i + 1 < limit && bytes[i] == b'/' && bytes[i + 1] == b'/' {
        i += 2;
        while i < limit && !matches!(bytes[i], b'\r' | b'\n') {
            i += 1;
        }
    }
    if i < limit && bytes[i] == b'\r' {
        i += 1;
    }
    if i < limit && bytes[i] == b'\n' {
        Some(i + 1)
    } else {
        None
    }
}

/// Surgically remove top-level field `key` (all duplicate occurrences if repeated)
/// from JSONC object `src`, preserving surrounding comments, BOM, and formatting.
///
/// If `key` does not exist in `src`, returns an owned copy of `src` unchanged.
pub fn remove_jsonc_field(src: &str, key: &str) -> Result<String, JsonParseError> {
    let mut current = String::from(src);
    loop {
        let scan = scan_top_level_object(&current)?;
        let Some(idx) = scan.props.iter().position(|p| {
            decode_quoted_key(&current[p.key_start..p.key_end]).as_deref() == Some(key)
        }) else {
            return Ok(current);
        };
        let prop = &scan.props[idx];
        let cb = current.as_bytes();
        let after_prop = prop.comma_pos.map_or(prop.val_end, |c| c + 1);

        // If removing the last property and it had no trailing comma, also drop the
        // preceding property's comma so strict RFC 8259 JSON stays strict JSON.
        let drop_prev_comma = if idx + 1 == scan.props.len() && prop.comma_pos.is_none() && idx > 0
        {
            scan.props[idx - 1].comma_pos
        } else {
            None
        };

        // Determine if this property owns its entire line.
        let mut line_start = prop.key_start;
        while line_start > scan.open_brace + 1 && matches!(cb[line_start - 1], b' ' | b'\t') {
            line_start -= 1;
        }
        let owns_line_prefix = line_start > scan.open_brace && cb[line_start - 1] == b'\n';
        let (rm_start, rm_end) = if owns_line_prefix
            && let Some(le) = whole_line_end(cb, after_prop, scan.close_brace)
        {
            (line_start, le)
        } else {
            let mut end = after_prop;
            while end < scan.close_brace && matches!(cb[end], b' ' | b'\t') {
                end += 1;
            }
            (prop.key_start, end)
        };

        let mut next = String::with_capacity(current.len());
        if let Some(pc) = drop_prev_comma {
            next.push_str(&current[..pc]);
            if !cb[pc + 1..rm_start]
                .iter()
                .all(|&b| b == b' ' || b == b'\t')
            {
                next.push_str(&current[pc + 1..rm_start]);
            }
        } else {
            next.push_str(&current[..rm_start]);
        }
        next.push_str(&current[rm_end..]);
        current = next;
    }
}

// ---------------------------------------------------------------------------
// RFC 7396 JSON Merge Patch (Arena DOM & Zero-DOM Tape/JSONC)
// ---------------------------------------------------------------------------

/// Apply an RFC 7396 JSON Merge Patch (`patch`) onto `target` inside `arena`,
/// returning the merged [`crate::Value`] handle.
#[cfg(feature = "dom")]
#[cfg_attr(docsrs, doc(cfg(feature = "dom")))]
pub fn merge_patch_arena(
    arena: &mut crate::Arena,
    target: crate::Value,
    patch: crate::Value,
) -> crate::Value {
    use crate::Value;

    let Value::Object(patch_obj) = patch else {
        return patch;
    };

    let mut patch_pairs: Vec<(u32, Value)> = {
        let (pks, pvs) = arena.object_entries(patch_obj);
        pks.iter().copied().zip(pvs.iter().copied()).collect()
    };
    let target_pairs: Vec<(u32, Value)> = match target {
        Value::Object(t_obj) => {
            let (tks, tvs) = arena.object_entries(t_obj);
            tks.iter().copied().zip(tvs.iter().copied()).collect()
        }
        _ => Vec::new(),
    };

    let mut staged: Vec<(u32, Value)> = Vec::with_capacity(target_pairs.len() + patch_pairs.len());
    for (tk, tv) in target_pairs {
        if let Some(pos) = patch_pairs.iter().position(|&(pk, _)| pk == tk) {
            let (_, pv) = patch_pairs[pos];
            // Mark consumed with `u32::MAX` sentinel
            patch_pairs[pos].0 = u32::MAX;
            if !pv.is_null() {
                let merged = merge_patch_arena(arena, tv, pv);
                staged.push((tk, merged));
            }
        } else {
            staged.push((tk, tv));
        }
    }

    for (pk, pv) in patch_pairs {
        if pk != u32::MAX && !pv.is_null() {
            let merged = merge_patch_arena(arena, Value::Null, pv);
            staged.push((pk, merged));
        }
    }

    let unsorted = staged.len() > 16;
    let obj_id = arena.push_object_staged(&mut staged, 0, false, unsorted);
    Value::Object(obj_id)
}

fn write_merged_tape(
    w: &mut JsonWriter<'_>,
    target: Option<TapeValue<'_, '_>>,
    patch: TapeValue<'_, '_>,
) {
    if !patch.is_object() {
        w.value_tape(patch);
        return;
    }

    // Deduplicate patch & target object entries on the stack for typical <= 16-key objects.
    let mut patch_entries: crate::bpath_prim::SmallBuf<(&str, TapeValue<'_, '_>), 16> =
        crate::bpath_prim::SmallBuf::new();
    for (pk, pv) in patch.object_iter() {
        if let Some(slot) = patch_entries
            .as_mut_slice()
            .iter_mut()
            .find(|(ek, _)| *ek == pk)
        {
            slot.1 = pv;
        } else {
            patch_entries.push((pk, pv));
        }
    }

    let mut target_entries: crate::bpath_prim::SmallBuf<(&str, TapeValue<'_, '_>), 16> =
        crate::bpath_prim::SmallBuf::new();
    if let Some(t) = target
        && t.is_object()
    {
        for (tk, tv) in t.object_iter() {
            if let Some(slot) = target_entries
                .as_mut_slice()
                .iter_mut()
                .find(|(ek, _)| *ek == tk)
            {
                slot.1 = tv;
            } else {
                target_entries.push((tk, tv));
            }
        }
    }

    let p_len = patch_entries.len();
    let mut consumed_bits: u64 = 0;
    let mut consumed_vec: Vec<bool> = if p_len > 64 {
        alloc::vec![false; p_len]
    } else {
        Vec::new()
    };
    w.begin_object();
    for &(tk, tv) in target_entries.as_slice() {
        if let Some(pos) = patch_entries
            .as_slice()
            .iter()
            .position(|(pk, _)| *pk == tk)
        {
            if p_len <= 64 {
                consumed_bits |= 1u64 << pos;
            } else {
                consumed_vec[pos] = true;
            }
            let pv = patch_entries.as_slice()[pos].1;
            if !pv.is_null() {
                w.key(tk);
                write_merged_tape(w, Some(tv), pv);
            }
        } else {
            w.key(tk).value_tape(tv);
        }
    }
    for (idx, &(pk, pv)) in patch_entries.as_slice().iter().enumerate() {
        let was_consumed = if p_len <= 64 {
            ((consumed_bits >> idx) & 1) != 0
        } else {
            consumed_vec[idx]
        };
        if !was_consumed && !pv.is_null() {
            w.key(pk);
            write_merged_tape(w, None, pv);
        }
    }
    w.end_object();
}

/// Apply an RFC 7396 JSON Merge Patch (`patch_jsonc`) onto `target_jsonc`
/// without constructing a DOM (`no_std + alloc`), returning compact RFC 8259 JSON.
///
/// Both `target_jsonc` and `patch_jsonc` accept standard JSON as well as JSONC
/// (UTF-8 BOM, `//` and `/* ... */` comments, and trailing commas).
pub fn merge_patch_json(target_jsonc: &str, patch_jsonc: &str) -> Result<String, JsonParseError> {
    let target_plain = strip_jsonc(target_jsonc)?;
    let patch_plain = strip_jsonc(patch_jsonc)?;
    let target_tape = parse_tape(&target_plain)?;
    let patch_tape = parse_tape(&patch_plain)?;
    Ok(JsonWriter::build(|w| {
        write_merged_tape(w, Some(target_tape.root()), patch_tape.root());
    }))
}

/// Apply an RFC 7396 JSON Merge Patch (`patch_jsonc`) onto `target_jsonc` while
/// surgically preserving top-level comments, BOM, and formatting when both
/// `target_jsonc` and `patch_jsonc` are JSON/JSONC objects.
///
/// Falls back to [`merge_patch_json`] when either document is not a JSON object.
pub fn merge_patch_jsonc_preserving(
    target_jsonc: &str,
    patch_jsonc: &str,
) -> Result<String, JsonParseError> {
    let patch_plain = strip_jsonc(patch_jsonc)?;
    let patch_tape = parse_tape(&patch_plain)?;
    let patch_root = patch_tape.root();
    if !patch_root.is_object() {
        return Ok(JsonWriter::build(|w| {
            w.value_tape(patch_root);
        }));
    }
    let Ok(scan) = scan_top_level_object(target_jsonc) else {
        return merge_patch_json(target_jsonc, patch_jsonc);
    };
    let _ = scan;

    let mut patch_entries: Vec<(&str, TapeValue<'_, '_>)> = Vec::new();
    for (pk, pv) in patch_root.object_iter() {
        if let Some(slot) = patch_entries.iter_mut().find(|(ek, _)| *ek == pk) {
            slot.1 = pv;
        } else {
            patch_entries.push((pk, pv));
        }
    }

    let mut doc = String::from(target_jsonc);
    for (pk, pv) in patch_entries {
        if pv.is_null() {
            doc = remove_jsonc_field(&doc, pk)?;
        } else if matches!(pv.node(), TapeNode::Object { .. }) {
            let cur_scan = scan_top_level_object(&doc)?;
            if let Some(existing) =
                cur_scan.props.iter().rev().find(|p| {
                    decode_quoted_key(&doc[p.key_start..p.key_end]).as_deref() == Some(pk)
                })
            {
                let child_src = &doc[existing.val_start..existing.val_end];
                let child_patch = pv.to_json_string();
                let merged_child = merge_patch_jsonc_preserving(child_src, &child_patch)?;
                doc = set_jsonc_field(&doc, pk, &merged_child)?;
            } else {
                let merged_new = JsonWriter::build(|w| {
                    write_merged_tape(w, None, pv);
                });
                doc = set_jsonc_field(&doc, pk, &merged_new)?;
            }
        } else {
            doc = set_jsonc_field(&doc, pk, &pv.to_json_string())?;
        }
    }
    Ok(doc)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::LazyOndemand;

    /// Pure byte-by-byte scalar reference oracle for verifying SIMD `strip_jsonc_in_place`.
    fn strip_jsonc_scalar_oracle(buf: &mut [u8]) -> Result<(), JsonParseError> {
        let len = buf.len();
        let mut i = 0;
        let mut line = 1usize;
        let mut col = 1usize;
        if len >= 3 && buf[0] == 0xEF && buf[1] == 0xBB && buf[2] == 0xBF {
            buf[0] = b' ';
            buf[1] = b' ';
            buf[2] = b' ';
            i = 3;
        }
        let mut prev_sig: Option<u8> = None;
        let mut last_sig: Option<(usize, u8)> = None;
        while i < len {
            let b = buf[i];
            match b {
                b' ' | b'\t' | b'\r' => {
                    i += 1;
                    col += 1;
                }
                b'\n' => {
                    i += 1;
                    line += 1;
                    col = 1;
                }
                b'"' => {
                    let start = i;
                    i += 1;
                    col += 1;
                    while i < len {
                        let sb = buf[i];
                        if sb == b'\\' {
                            i += 1;
                            col += 1;
                            if i < len {
                                if buf[i] == b'\n' {
                                    line += 1;
                                    col = 1;
                                } else {
                                    col += 1;
                                }
                                i += 1;
                            }
                        } else if sb == b'"' {
                            i += 1;
                            col += 1;
                            break;
                        } else if sb == b'\n' {
                            i += 1;
                            line += 1;
                            col = 1;
                        } else {
                            i += 1;
                            col += 1;
                        }
                    }
                    prev_sig = last_sig.map(|(_, ch)| ch);
                    last_sig = Some((start, b'"'));
                }
                b'/' if i + 1 < len && buf[i + 1] == b'/' => {
                    buf[i] = b' ';
                    buf[i + 1] = b' ';
                    i += 2;
                    col += 2;
                    while i < len && !matches!(buf[i], b'\n' | b'\r') {
                        buf[i] = b' ';
                        i += 1;
                        col += 1;
                    }
                }
                b'/' if i + 1 < len && buf[i + 1] == b'*' => {
                    let (open_line, open_col) = (line, col);
                    buf[i] = b' ';
                    buf[i + 1] = b' ';
                    i += 2;
                    col += 2;
                    let mut closed = false;
                    while i < len {
                        if buf[i] == b'*' && i + 1 < len && buf[i + 1] == b'/' {
                            buf[i] = b' ';
                            buf[i + 1] = b' ';
                            i += 2;
                            col += 2;
                            closed = true;
                            break;
                        }
                        if buf[i] == b'\n' {
                            line += 1;
                            col = 1;
                        } else {
                            if buf[i] != b'\r' {
                                buf[i] = b' ';
                            }
                            col += 1;
                        }
                        i += 1;
                    }
                    if !closed {
                        return Err(JsonParseError {
                            message: String::from("unterminated block comment"),
                            line: open_line,
                            col: open_col,
                        });
                    }
                }
                b'}' | b']' => {
                    if let Some((comma_idx, b',')) = last_sig
                        && !matches!(prev_sig, None | Some(b'{' | b'[' | b',' | b':'))
                    {
                        buf[comma_idx] = b' ';
                    }
                    prev_sig = last_sig.map(|(_, ch)| ch);
                    last_sig = Some((i, b));
                    i += 1;
                    col += 1;
                }
                _ => {
                    prev_sig = last_sig.map(|(_, ch)| ch);
                    last_sig = Some((i, b));
                    i += 1;
                    col += 1;
                }
            }
        }
        Ok(())
    }

    #[test]
    fn simd_strip_matches_scalar_oracle_across_alignments() {
        let base = "\u{feff} // long header comment exceeding 64 bytes ----------------------------------------\r\n\
            {\n\
                \"long_clean_string_key_exceeding_32_bytes_abcdef\": \"value with 🦝 UTF-8 and /* fake */ and // fake and \\\"escaped\\\" quotes exceeding 64 bytes!\",\n\
                \"numbers_and_spaces\": [   1234567890   ,   9876543210   ,   true   ,   false   ,   null   ,   ],\n\
                /* multiline block comment\n\
                   with stars *** and slashes /// and UTF-8 日本語 */\n\
                \"trailing_obj\": { \"x\": 1, }\n\
            }\n";
        for pad in 0..70 {
            let mut input = " ".repeat(pad);
            input.push_str(base.trim_start_matches('\u{feff}'));
            let mut a = input.as_bytes().to_vec();
            let mut b = a.clone();
            strip_jsonc_in_place(&mut a).unwrap();
            strip_jsonc_scalar_oracle(&mut b).unwrap();
            assert_eq!(a, b, "mismatch at pad={pad}");
        }
    }

    #[test]
    fn strips_bom_comments_and_trailing_commas() {
        let src = "\u{feff}// head\r\n{ /* a\n * b **/ \"version\": 1,\n\
                   \"width\": 700, // tail\n\
                   \"args\": [\"--height\", \"80%\", /* last */ ], /* end */\n}\n// after";
        let plain = strip_jsonc(src).unwrap();
        assert_eq!(plain.len(), src.len());
        let tape = parse_tape(&plain).unwrap();
        let root = tape.root();
        assert_eq!(root.get("version").and_then(|v| v.as_i64()), Some(1));
        assert_eq!(root.get("width").and_then(|v| v.as_i64()), Some(700));
        let args = root.get("args").unwrap();
        assert_eq!(args.get_index(0).and_then(|v| v.as_str()), Some("--height"));
        assert_eq!(args.get_index(1).and_then(|v| v.as_str()), Some("80%"));
        assert!(args.get_index(2).is_none());
    }

    #[test]
    fn preserves_comment_and_comma_like_strings_and_utf8() {
        let src = r#"{
            // comentário com acentuação e emoji 🦝
            "url": "https://example.com/a/*b*/",
            "comma_obj": ",}",
            "comma_arr": ",]",
            "escaped": "q\"//not-a-comment\\",
            "empty": "",
            /* bloco com UTF-8: 日本語
               segunda linha */
        }"#;
        let plain = strip_jsonc(src).unwrap();
        let tape = parse_tape(&plain).unwrap();
        let root = tape.root();
        assert_eq!(
            root.get("url").and_then(|v| v.as_str()),
            Some("https://example.com/a/*b*/")
        );
        assert_eq!(root.get("comma_obj").and_then(|v| v.as_str()), Some(",}"));
        assert_eq!(root.get("comma_arr").and_then(|v| v.as_str()), Some(",]"));
        assert_eq!(
            root.get("escaped").and_then(|v| v.as_str()),
            Some("q\"//not-a-comment\\")
        );
        assert_eq!(root.get("empty").and_then(|v| v.as_str()), Some(""));
    }

    #[test]
    fn nested_trailing_commas_and_in_place_tape() {
        let mut buf = br#"{"a": [1, {"b": [true, false,],},],}"#.to_vec();
        let tape = parse_tape_jsonc_in_place(&mut buf).unwrap();
        let b = tape
            .root()
            .get("a")
            .and_then(|a| a.get_index(1))
            .and_then(|o| o.get("b"))
            .unwrap();
        assert_eq!(b.get_index(0).and_then(|v| v.as_bool()), Some(true));
        assert_eq!(b.get_index(1).and_then(|v| v.as_bool()), Some(false));
        assert!(b.get_index(2).is_none());
    }

    #[test]
    fn rejects_invalid_commas_and_unterminated_block_comment() {
        for bad in [
            "{,}",
            "[,]",
            "{\"a\": 1,,}",
            "{\"a\": [1,,]}",
            "{\"a\": ,}",
            ",}",
            "{\"a\": 1 \"b\": 2}",
        ] {
            let plain = strip_jsonc(bad).unwrap();
            assert!(parse_tape(&plain).is_err(), "expected error for {bad}");
        }

        let err = strip_jsonc("{\n  \"a\": 1,\n    /* unclosed\n}").unwrap_err();
        assert_eq!(err.line, 3);
        assert_eq!(err.col, 5);
    }

    #[test]
    fn preserves_downstream_error_line_and_col_and_ondemand() {
        let src =
            "// comment line 1\n{\n  /* block\n     line 4 */\n  \"ok\": 123,\n  \"bad\": truX\n}";
        let plain = strip_jsonc(src).unwrap();
        let mut lazy = LazyOndemand::new(&plain).unwrap();
        assert_eq!(
            lazy.root()
                .unwrap()
                .find_field_with("ok", |v| v.as_i64())
                .unwrap(),
            Some(Some(123))
        );
        let err = parse_tape(&plain).unwrap_err();
        assert_eq!(err.line, 6);
    }

    #[test]
    fn surgical_set_and_remove_preserve_comments_and_inline_notes() {
        let src = "\u{feff}// Top config comment\n{\n  // Port setting\n  \"port\": 8080 // inline comment without comma\n}\n";
        // Appending a new key must place the comma right after `8080`, NEVER inside `// inline comment`!
        let step1 = set_jsonc_field(src, "host", "\"127.0.0.1\"").unwrap();
        assert!(step1.contains("\"port\": 8080, // inline comment without comma"));
        assert!(step1.contains("  \"host\": \"127.0.0.1\"\n}"));
        assert!(step1.starts_with("\u{feff}// Top config comment\n"));

        // Updating an existing key preserves surrounding comments verbatim
        let step2 = set_jsonc_field(&step1, "port", "9090").unwrap();
        assert!(
            step2.contains("// Port setting\n  \"port\": 9090, // inline comment without comma")
        );

        // Removing `"host"` drops the comma added to `"port"` and keeps comments intact
        let step3 = remove_jsonc_field(&step2, "host").unwrap();
        assert!(
            step3.contains("// Port setting\n  \"port\": 9090 // inline comment without comma")
        );
        let plain = strip_jsonc(&step3).unwrap();
        let tape = parse_tape(&plain).unwrap();
        assert_eq!(tape.root().get("port").and_then(|v| v.as_i64()), Some(9090));
        assert!(tape.root().get("host").is_none());

        // Empty object insertion & strict single-line removal
        let empty_set = set_jsonc_field("{}", "a", "1").unwrap();
        assert_eq!(empty_set, r#"{"a": 1}"#);
        let single_two = set_jsonc_field(&empty_set, "b", "2").unwrap();
        assert_eq!(single_two, r#"{"a": 1, "b": 2}"#);
        let removed_b = remove_jsonc_field(&single_two, "b").unwrap();
        assert_eq!(removed_b, r#"{"a": 1}"#);
    }

    #[test]
    fn rfc7396_appendix_a_vectors_and_preserving_merge() {
        const VECTORS: &[(&str, &str, &str)] = &[
            (r#"{"a":"b"}"#, r#"{"a":"c"}"#, r#"{"a":"c"}"#),
            (r#"{"a":"b"}"#, r#"{"b":"c"}"#, r#"{"a":"b","b":"c"}"#),
            (r#"{"a":"b"}"#, r#"{"a":null}"#, r#"{}"#),
            (r#"{"a":"b","b":"c"}"#, r#"{"a":null}"#, r#"{"b":"c"}"#),
            (r#"{"a":["b"]}"#, r#"{"a":"c"}"#, r#"{"a":"c"}"#),
            (r#"{"a":"c"}"#, r#"{"a":["b"]}"#, r#"{"a":["b"]}"#),
            (
                r#"{"a":{"b":"c"}}"#,
                r#"{"a":{"b":"d","c":null}}"#,
                r#"{"a":{"b":"d"}}"#,
            ),
            (r#"{"a":[{"b":"c"}]}"#, r#"{"a":[1]}"#, r#"{"a":[1]}"#),
            (r#"["a","b"]"#, r#"["c","d"]"#, r#"["c","d"]"#),
            (r#"{"a":"b"}"#, r#"["c"]"#, r#"["c"]"#),
            (r#"{"a":"foo"}"#, r#"null"#, r#"null"#),
            (r#"{"a":"foo"}"#, r#""bar""#, r#""bar""#),
            (r#"{"e":null}"#, r#"{"a":1}"#, r#"{"e":null,"a":1}"#),
            (r#"[1,2]"#, r#"{"a":"b","c":null}"#, r#"{"a":"b"}"#),
            (
                r#"{}"#,
                r#"{"a":{"bb":{"ccc":null}}}"#,
                r#"{"a":{"bb":{}}}"#,
            ),
        ];

        for &(target, patch, expected) in VECTORS {
            let got = merge_patch_json(target, patch).unwrap();
            assert_eq!(got, expected, "tape merge failed for {target} + {patch}");

            #[cfg(feature = "dom")]
            {
                let mut arena = crate::parse(target).unwrap();
                let t_root = arena.root();
                let p_arena = crate::parse(patch).unwrap();
                // Import patch into `arena` by parsing into a combined representation:
                let combined = alloc::format!("[{},{}]", target, patch);
                let mut both = crate::parse(&combined).unwrap();
                let arr = both.root();
                let tv = arr.get_index(&both, 0).unwrap();
                let pv = arr.get_index(&both, 1).unwrap();
                let merged = merge_patch_arena(&mut both, tv, pv);
                assert_eq!(
                    crate::to_string(merged, &both),
                    expected,
                    "arena merge failed for {target} + {patch}"
                );
                let _ = (t_root, p_arena, &mut arena);
            }
        }

        // Comment-preserving nested JSONC merge patch
        let jsonc_doc = "{\n  // database section\n  \"db\": {\n    // keep comment\n    \"host\": \"localhost\",\n    \"legacy\": true\n  },\n  \"obsolete\": 1\n}\n";
        let patch_doc = "// override\n{\n  \"db\": { \"host\": \"db.internal\", \"legacy\": null, \"pool\": 16, },\n  \"obsolete\": null,\n}";
        let preserved = merge_patch_jsonc_preserving(jsonc_doc, patch_doc).unwrap();
        assert!(preserved.contains("// database section"));
        assert!(preserved.contains("// keep comment"));
        let plain = strip_jsonc(&preserved).unwrap();
        let tape = parse_tape(&plain).unwrap();
        let db = tape.root().get("db").unwrap();
        assert_eq!(db.get("host").and_then(|v| v.as_str()), Some("db.internal"));
        assert_eq!(db.get("pool").and_then(|v| v.as_i64()), Some(16));
        assert!(db.get("legacy").is_none());
        assert!(tape.root().get("obsolete").is_none());
    }

    #[cfg(feature = "dom")]
    #[test]
    fn parse_jsonc_dom() {
        let arena = parse_jsonc("{\n  // flag\n  \"ok\": true,\n}").unwrap();
        assert_eq!(
            arena.root().get(&arena, "ok").and_then(|v| v.as_bool()),
            Some(true)
        );
    }

    #[test]
    fn auto_json_jsonc_routing_and_error_fidelity() {
        assert!(!has_leading_jsonc(br#"  {"url":"https://a/b","c":"//x"}"#));
        assert!(has_leading_jsonc(b"\xEF\xBB\xBF{\"a\":1}"));
        assert!(has_leading_jsonc(b"  \n // hdr\n{\"a\":1}"));
        assert!(!is_jsonc_candidate(
            br#"{"url":"https://example.com/*not_comment*/","arr":"[1,2,]"}"#
        ));
        assert!(is_jsonc_candidate(br#"{"a": [1, 2, ]}"#));
        assert!(is_jsonc_candidate(b"{\"a\": 1 /* mid */ }"));

        let mut sc = crate::ParserScratch::new();
        let mut tape = crate::Tape::new();
        let mut plain = br#"{"a":42,"url":"https://x.test"}"#.to_vec();
        assert_eq!(
            parse_tape_auto_in_place(&mut plain, &mut sc, &mut tape).unwrap(),
            AutoFormat::Json
        );
        assert_eq!(tape.root().get("a").and_then(|v| v.as_i64()), Some(42));

        let mut trailing = br#"{"a": 42, "tags": ["x",],}"#.to_vec();
        assert_eq!(
            parse_tape_auto_in_place(&mut trailing, &mut sc, &mut tape).unwrap(),
            AutoFormat::Jsonc
        );
        assert_eq!(tape.root().get("a").and_then(|v| v.as_i64()), Some(42));

        let (flat, fmt) =
            parse_flat_auto("\u{feff}// lead\n{\"k\": [1, 2,], /* c */ \"ok\": true}\n").unwrap();
        assert_eq!(fmt, AutoFormat::Jsonc);
        assert_eq!(
            flat.root().get(&flat, "ok").and_then(|v| v.as_bool()),
            Some(true)
        );

        let mut bad_json_with_url = br#"{"url":"https://a","bad":@}"#.to_vec();
        assert!(parse_tape_auto_in_place(&mut bad_json_with_url, &mut sc, &mut tape).is_err());

        #[cfg(feature = "dom")]
        {
            let a = parse_auto(r#"{"a": 1, /* c */ }"#).unwrap();
            assert_eq!(a.root().get(&a, "a").and_then(|v| v.as_i64()), Some(1));
            let b = parse_auto_bytes(b"\xEF\xBB\xBF[10, 20,]").unwrap();
            assert_eq!(b.root().get_index(&b, 1).and_then(|v| v.as_i64()), Some(20));
        }
    }
}
