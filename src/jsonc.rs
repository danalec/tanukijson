// SPDX-License-Identifier: AGPL-3.0-only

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

/// 5-plane nibble-classify lookup tables covering all JSONC outer stop & whitespace bytes:
/// - bit 0 (`0x01`): `\n` (`0x0A`)
/// - bit 1 (`0x02`): `"` (`0x22`), `,` (`0x2C`), `/` (`0x2F`)
/// - bit 2 (`0x04`): `]` (`0x5D`), `}` (`0x7D`)
/// - bit 3 (`0x08`): `\t` (`0x09`), `\r` (`0x0D`)
/// - bit 4 (`0x10`): `' '` (`0x20`)
///
/// - `strip_jsonc`: `stop = 0x07`, `ws = 0x18`
#[allow(dead_code)]
const JSONC_LO_TBL: [u8; 16] = [
    0x10, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x08, 0x01, 0x00, 0x02, 0x0C, 0x00, 0x02,
];
#[allow(dead_code)]
const JSONC_HI_TBL: [u8; 16] = [
    0x09, 0x00, 0x12, 0x00, 0x00, 0x04, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
];

#[allow(dead_code)]
#[inline(always)]
fn prefix_xor_u32(mut x: u32) -> u32 {
    x ^= x << 1;
    x ^= x << 2;
    x ^= x << 4;
    x ^= x << 8;
    x ^= x << 16;
    x
}

crate::x86_sse2! {
mod x86_jsonc {
    use super::*;
    use crate::x86_arch::*;

    /// Whole-pass AVX-512BW (64 B/iter) + BMI1/BMI2/LZCNT/POPCNT JSONC stripper using a
    /// 5-plane `vpshufb` nibble classifier, in-register 64-byte stop draining (zero reloads
    /// for in-block strings, commas, braces, newlines, and `//` comments), and vectorized
    /// `/* */` block-comment space fills.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,bmi1,bmi2,lzcnt,popcnt")]
    pub(super) unsafe fn strip_jsonc_avx512(buf: &mut [u8]) -> Result<(), JsonParseError> {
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

        let v_quote = _mm512_set1_epi8(b'"' as i8);
        let v_bslash = _mm512_set1_epi8(b'\\' as i8);
        let v_nl = _mm512_set1_epi8(b'\n' as i8);
        let v_sp = _mm512_set1_epi8(b' ' as i8);
        let v_cr = _mm512_set1_epi8(b'\r' as i8);
        let v_star = _mm512_set1_epi8(b'*' as i8);

        let v_0f = _mm512_set1_epi8(0x0F);
        let v_stop_bits = _mm512_set1_epi8(0x07);
        let v_ws_bits = _mm512_set1_epi8(0x18);
        let v_lo_tbl =
            _mm512_broadcast_i32x4(unsafe { _mm_loadu_si128(JSONC_LO_TBL.as_ptr() as _) });
        let v_hi_tbl =
            _mm512_broadcast_i32x4(unsafe { _mm_loadu_si128(JSONC_HI_TBL.as_ptr() as _) });

        let mut prev_sig: Option<u8> = None;
        let mut last_sig: Option<(usize, u8)> = None;

        'outer: while i < len {
            while i + 64 <= len {
                let block_start = i;
                // SAFETY: `block_start + 64 <= len`.
                let v =
                    unsafe { _mm512_loadu_si512(buf.as_ptr().add(block_start) as *const __m512i) };
                let lo = _mm512_and_si512(v, v_0f);
                let hi = _mm512_and_si512(_mm512_srli_epi16(v, 4), v_0f);
                let cls = _mm512_and_si512(
                    _mm512_shuffle_epi8(v_lo_tbl, lo),
                    _mm512_shuffle_epi8(v_hi_tbl, hi),
                );
                let stop_mask = _mm512_test_epi8_mask(cls, v_stop_bits);
                let ws_mask = _mm512_test_epi8_mask(cls, v_ws_bits);
                if stop_mask == 0 {
                    advance_clean_mask64(buf, block_start, 64, ws_mask, &mut prev_sig, &mut last_sig);
                    i = block_start + 64;
                    col += 64;
                    continue;
                }
                let mut rem_stop = stop_mask;
                let mut cur = 0usize;
                let mut str_stops_cached: Option<u64> = None;
                let mut crlf_cached: Option<u64> = None;
                while rem_stop != 0 {
                    let stop_rel = rem_stop.trailing_zeros() as usize;
                    if stop_rel > cur {
                        advance_clean_mask64(
                            buf,
                            block_start + cur,
                            stop_rel - cur,
                            ws_mask >> cur,
                            &mut prev_sig,
                            &mut last_sig,
                        );
                        col += stop_rel - cur;
                    }
                    let pos = block_start + stop_rel;
                    let b = buf[pos];
                    match b {
                        b'\n' => {
                            line += 1;
                            col = 1;
                            cur = stop_rel + 1;
                            rem_stop &= rem_stop.wrapping_sub(1);
                        }
                        b'}' | b']' => {
                            if let Some((comma_idx, b',')) = last_sig
                                && !matches!(prev_sig, None | Some(b'{' | b'[' | b',' | b':'))
                            {
                                buf[comma_idx] = b' ';
                            }
                            prev_sig = last_sig.map(|(_, ch)| ch);
                            last_sig = Some((pos, b));
                            col += 1;
                            cur = stop_rel + 1;
                            rem_stop &= rem_stop.wrapping_sub(1);
                        }
                        b',' => {
                            prev_sig = last_sig.map(|(_, ch)| ch);
                            last_sig = Some((pos, b','));
                            col += 1;
                            cur = stop_rel + 1;
                            rem_stop &= rem_stop.wrapping_sub(1);
                        }
                        b'"' => {
                            let str_stops = *str_stops_cached.get_or_insert_with(|| {
                                _mm512_cmpeq_epi8_mask(v, v_quote)
                                    | _mm512_cmpeq_epi8_mask(v, v_bslash)
                                    | _mm512_cmpeq_epi8_mask(v, v_nl)
                            });
                            let mut s_rel = stop_rel + 1;
                            col += 1;
                            let mut closed_in_block = false;
                            let mut escape_pending = false;
                            while s_rel < 64 {
                                let s_mask = str_stops & !((1u64 << s_rel) - 1);
                                if s_mask == 0 {
                                    col += 64 - s_rel;
                                    break;
                                }
                                let hit_rel = s_mask.trailing_zeros() as usize;
                                col += hit_rel - s_rel;
                                let sb = buf[block_start + hit_rel];
                                if sb == b'"' {
                                    col += 1;
                                    cur = hit_rel + 1;
                                    closed_in_block = true;
                                    break;
                                } else if sb == b'\\' {
                                    col += 1;
                                    if hit_rel + 1 < 64 {
                                        if buf[block_start + hit_rel + 1] == b'\n' {
                                            line += 1;
                                            col = 1;
                                        } else {
                                            col += 1;
                                        }
                                        s_rel = hit_rel + 2;
                                    } else {
                                        escape_pending = true;
                                        break;
                                    }
                                } else {
                                    line += 1;
                                    col = 1;
                                    s_rel = hit_rel + 1;
                                }
                            }
                            if closed_in_block {
                                prev_sig = last_sig.map(|(_, ch)| ch);
                                last_sig = Some((pos, b'"'));
                                if cur < 64 {
                                    rem_stop &= !((1u64 << cur) - 1);
                                } else {
                                    rem_stop = 0;
                                }
                            } else {
                                i = block_start + 64;
                                if escape_pending && i < len {
                                    if buf[i] == b'\n' {
                                        line += 1;
                                        col = 1;
                                    } else {
                                        col += 1;
                                    }
                                    i += 1;
                                }
                                while i < len {
                                    let mut found = None;
                                    let mut at = i;
                                    while at + 64 <= len {
                                        let sv = unsafe {
                                            _mm512_loadu_si512(
                                                buf.as_ptr().add(at) as *const __m512i
                                            )
                                        };
                                        let m = _mm512_cmpeq_epi8_mask(sv, v_quote)
                                            | _mm512_cmpeq_epi8_mask(sv, v_bslash)
                                            | _mm512_cmpeq_epi8_mask(sv, v_nl);
                                        if m != 0 {
                                            found = Some(at + m.trailing_zeros() as usize);
                                            break;
                                        }
                                        at += 64;
                                    }
                                    let stop_pos = match found {
                                        Some(p) => Some(p),
                                        None => find_str_stop_swar(&buf[at..]).map(|p| at + p),
                                    };
                                    if let Some(sp) = stop_pos {
                                        col += sp - i;
                                        i = sp;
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
                                last_sig = Some((pos, b'"'));
                                continue 'outer;
                            }
                        }
                        b'/' if pos + 1 < len && buf[pos + 1] == b'/' => {
                            let crlf = *crlf_cached.get_or_insert_with(|| {
                                _mm512_cmpeq_epi8_mask(v, v_nl) | _mm512_cmpeq_epi8_mask(v, v_cr)
                            });
                            let after_sl = stop_rel + 2;
                            let in_blk = if after_sl < 64 {
                                crlf & !((1u64 << after_sl) - 1)
                            } else {
                                0
                            };
                            if in_blk != 0 {
                                let nl_rel = in_blk.trailing_zeros() as usize;
                                buf[pos..block_start + nl_rel].fill(b' ');
                                col += nl_rel - stop_rel;
                                cur = nl_rel;
                                rem_stop &= !((1u64 << cur) - 1);
                            } else {
                                i = pos;
                                break;
                            }
                        }
                        b'/' if pos + 1 < len && buf[pos + 1] == b'*' => {
                            i = pos;
                            break;
                        }
                        _ => {
                            prev_sig = last_sig.map(|(_, ch)| ch);
                            last_sig = Some((pos, b));
                            col += 1;
                            cur = stop_rel + 1;
                            rem_stop &= rem_stop.wrapping_sub(1);
                        }
                    }
                }
                if rem_stop != 0 {
                    break;
                }
                if cur < 64 {
                    advance_clean_mask64(
                        buf,
                        block_start + cur,
                        64 - cur,
                        ws_mask >> cur,
                        &mut prev_sig,
                        &mut last_sig,
                    );
                    col += 64 - cur;
                }
                i = block_start + 64;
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
                        while at + 64 <= len {
                            // SAFETY: `at + 64 <= len`.
                            let v = unsafe {
                                _mm512_loadu_si512(buf.as_ptr().add(at) as *const __m512i)
                            };
                            let m = _mm512_cmpeq_epi8_mask(v, v_quote)
                                | _mm512_cmpeq_epi8_mask(v, v_bslash)
                                | _mm512_cmpeq_epi8_mask(v, v_nl);
                            if m != 0 {
                                found = Some(at + m.trailing_zeros() as usize);
                                break;
                            }
                            at += 64;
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
                    while at + 64 <= len {
                        // SAFETY: `at + 64 <= len`.
                        let v = unsafe {
                            _mm512_loadu_si512(buf.as_ptr().add(at) as *const __m512i)
                        };
                        let m = _mm512_cmpeq_epi8_mask(v, v_nl)
                            | _mm512_cmpeq_epi8_mask(v, v_cr);
                        if m != 0 {
                            end_pos = Some(at + m.trailing_zeros() as usize);
                            break;
                        }
                        at += 64;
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
                        while i + 64 <= len {
                            // SAFETY: `i + 64 <= len`.
                            let v = unsafe {
                                _mm512_loadu_si512(buf.as_ptr().add(i) as *const __m512i)
                            };
                            let m = _mm512_cmpeq_epi8_mask(v, v_star)
                                | _mm512_cmpeq_epi8_mask(v, v_nl)
                                | _mm512_cmpeq_epi8_mask(v, v_cr);
                            if m == 0 {
                                unsafe {
                                    _mm512_storeu_si512(
                                        buf.as_mut_ptr().add(i) as *mut __m512i,
                                        v_sp,
                                    );
                                }
                                i += 64;
                                col += 64;
                                continue;
                            }
                            let first = m.trailing_zeros() as usize;
                            if first > 0 {
                                buf[i..i + first].fill(b' ');
                                i += first;
                                col += first;
                            }
                            break;
                        }
                        if i >= len {
                            break;
                        }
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

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn prefix_xor_u64(mut x: u64) -> u64 {
        x ^= x << 1;
        x ^= x << 2;
        x ^= x << 4;
        x ^= x << 8;
        x ^= x << 16;
        x ^= x << 32;
        x
    }

    /// Whole-pass AVX-512BW (64 B/iter) `is_jsonc_candidate` scanner using branchless
    /// `prefix_xor` string tracking (1 load per 64 B, zero per-string reloads).
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,bmi1,bmi2,lzcnt,popcnt")]
    pub(super) unsafe fn is_jsonc_candidate_avx512(bytes: &[u8]) -> bool {
        let len = bytes.len();
        let mut i = 0usize;
        let mut in_string = false;
        let mut prev_esc = false;
        let mut last_was_comma = false;

        let v_quote = _mm512_set1_epi8(b'"' as i8);
        let v_bslash = _mm512_set1_epi8(b'\\' as i8);
        let v_slash = _mm512_set1_epi8(b'/' as i8);
        let v_rbrace = _mm512_set1_epi8(b'}' as i8);
        let v_rbrack = _mm512_set1_epi8(b']' as i8);
        let v_comma = _mm512_set1_epi8(b',' as i8);
        let v_sp = _mm512_set1_epi8(b' ' as i8);
        let v_tab = _mm512_set1_epi8(b'\t' as i8);
        let v_cr = _mm512_set1_epi8(b'\r' as i8);
        let v_nl = _mm512_set1_epi8(b'\n' as i8);

        while i + 64 <= len {
            let v = unsafe { _mm512_loadu_si512(bytes.as_ptr().add(i) as *const __m512i) };
            let quote_mask = _mm512_cmpeq_epi8_mask(v, v_quote);
            let bslash_mask = _mm512_cmpeq_epi8_mask(v, v_bslash);
            let (real_quotes, next_esc) = if bslash_mask == 0 && !prev_esc {
                (quote_mask, false)
            } else {
                let eff_bs = bslash_mask & !u64::from(prev_esc);
                let starts = eff_bs & !(eff_bs << 1);
                let (even_c, _) = eff_bs.overflowing_add(starts & 0x5555_5555_5555_5555);
                let (odd_c, n_esc) = eff_bs.overflowing_add(starts & 0xAAAA_AAAA_AAAA_AAAA);
                let escaped_non_bs = u64::from(prev_esc)
                    | ((even_c & !eff_bs) & 0xAAAA_AAAA_AAAA_AAAA)
                    | ((odd_c & !eff_bs) & 0x5555_5555_5555_5555);
                (quote_mask & !escaped_non_bs, n_esc)
            };
            let mut in_str = prefix_xor_u64(real_quotes);
            if in_string {
                in_str = !in_str;
            }
            let next_in_string = (in_str >> 63) != 0;
            let inside_body = in_str & !real_quotes;
            let strictly_outside = !(in_str | real_quotes);
            let nl_mask = _mm512_cmpeq_epi8_mask(v, v_nl);
            // Fall back to scalar on malformed inputs (raw `\n` inside string or `\` outside string).
            if (inside_body & nl_mask) != 0 || (bslash_mask & strictly_outside) != 0 {
                return is_jsonc_candidate_scalar(bytes);
            }

            let slash_out = _mm512_cmpeq_epi8_mask(v, v_slash) & strictly_outside;
            if slash_out != 0 {
                let mut sm = slash_out;
                while sm != 0 {
                    let pos = i + sm.trailing_zeros() as usize;
                    if pos + 1 < len && (bytes[pos + 1] == b'/' || bytes[pos + 1] == b'*') {
                        return true;
                    }
                    sm &= sm.wrapping_sub(1);
                }
            }

            let close_out = (_mm512_cmpeq_epi8_mask(v, v_rbrace)
                | _mm512_cmpeq_epi8_mask(v, v_rbrack))
                & strictly_outside;
            let comma_out = _mm512_cmpeq_epi8_mask(v, v_comma) & strictly_outside;
            let mut ws_cached: Option<u64> = None;
            if close_out != 0 {
                let ws_mask = *ws_cached.get_or_insert_with(|| {
                    _mm512_cmpeq_epi8_mask(v, v_sp)
                        | _mm512_cmpeq_epi8_mask(v, v_tab)
                        | _mm512_cmpeq_epi8_mask(v, v_cr)
                        | nl_mask
                });
                let mut cm = close_out;
                while cm != 0 {
                    let lane = cm.trailing_zeros() as usize;
                    let before = (!ws_mask) & ((1u64 << lane) - 1);
                    if before != 0 {
                        let prev_rel = 63 - (before.leading_zeros() as usize);
                        if bytes[i + prev_rel] == b',' {
                            return true;
                        }
                    } else if last_was_comma {
                        return true;
                    }
                    cm &= cm.wrapping_sub(1);
                }
            }
            if !next_in_string {
                if comma_out != 0 || last_was_comma {
                    let ws_mask = *ws_cached.get_or_insert_with(|| {
                        _mm512_cmpeq_epi8_mask(v, v_sp)
                            | _mm512_cmpeq_epi8_mask(v, v_tab)
                            | _mm512_cmpeq_epi8_mask(v, v_cr)
                            | nl_mask
                    });
                    let non_ws = !ws_mask;
                    if non_ws != 0 {
                        let last_rel = 63 - (non_ws.leading_zeros() as usize);
                        last_was_comma = bytes[i + last_rel] == b',';
                    }
                }
            } else {
                last_was_comma = false;
            }
            in_string = next_in_string;
            prev_esc = if next_in_string { next_esc } else { false };
            i += 64;
        }
        let mut last_sig = if last_was_comma { b',' } else { 0u8 };
        if in_string {
            if prev_esc {
                i = i.saturating_add(1);
            }
            while i < len {
                let Some(rel) = find_str_stop_swar(&bytes[i..]) else {
                    return false;
                };
                i += rel;
                match bytes[i] {
                    b'\\' => i = i.saturating_add(2),
                    _ => {
                        i += 1;
                        break;
                    }
                }
            }
            last_sig = b'"';
        }
        while i < len {
            match bytes[i] {
                b' ' | b'\t' | b'\n' | b'\r' => i += 1,
                b'"' => {
                    i += 1;
                    while i < len {
                        let Some(rel) = find_str_stop_swar(&bytes[i..]) else {
                            return false;
                        };
                        i += rel;
                        match bytes[i] {
                            b'\\' => i = i.saturating_add(2),
                            _ => {
                                i += 1;
                                break;
                            }
                        }
                    }
                    last_sig = b'"';
                }
                b'/' if i + 1 < len && (bytes[i + 1] == b'/' || bytes[i + 1] == b'*') => {
                    return true;
                }
                b'}' | b']' if last_sig == b',' => return true,
                b => {
                    last_sig = b;
                    i += 1;
                }
            }
        }
        false
    }

    /// Whole-pass AVX2 (32 B/iter) `is_jsonc_candidate` scanner using branchless `prefix_xor`
    /// string tracking (1 load per 32 B, zero per-string reloads).
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
    pub(super) unsafe fn is_jsonc_candidate_avx2(bytes: &[u8]) -> bool {
        let len = bytes.len();
        let mut i = 0usize;
        let mut in_string = false;
        let mut prev_esc = false;
        let mut last_was_comma = false;

        let v_slash = _mm256_set1_epi8(b'/' as i8);
        let v_quote = _mm256_set1_epi8(b'"' as i8);
        let v_bslash = _mm256_set1_epi8(b'\\' as i8);
        let v_rbrace = _mm256_set1_epi8(b'}' as i8);
        let v_rbrack = _mm256_set1_epi8(b']' as i8);
        let v_comma = _mm256_set1_epi8(b',' as i8);
        let v_sp = _mm256_set1_epi8(b' ' as i8);
        let v_tab = _mm256_set1_epi8(b'\t' as i8);
        let v_cr = _mm256_set1_epi8(b'\r' as i8);
        let v_nl = _mm256_set1_epi8(b'\n' as i8);

        while i + 32 <= len {
            let v = unsafe { _mm256_loadu_si256(bytes.as_ptr().add(i) as *const __m256i) };
            let quote_mask = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, v_quote)) as u32;
            let bslash_mask = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, v_bslash)) as u32;
            let (real_quotes, next_esc) = if bslash_mask == 0 && !prev_esc {
                (quote_mask, false)
            } else {
                let eff_bs = bslash_mask & !u32::from(prev_esc);
                let starts = eff_bs & !(eff_bs << 1);
                let (even_c, _) = eff_bs.overflowing_add(starts & 0x5555_5555);
                let (odd_c, n_esc) = eff_bs.overflowing_add(starts & 0xAAAA_AAAA);
                let escaped_non_bs = u32::from(prev_esc)
                    | ((even_c & !eff_bs) & 0xAAAA_AAAA)
                    | ((odd_c & !eff_bs) & 0x5555_5555);
                (quote_mask & !escaped_non_bs, n_esc)
            };
            let mut in_str = prefix_xor_u32(real_quotes);
            if in_string {
                in_str = !in_str;
            }
            let next_in_string = (in_str >> 31) != 0;
            let inside_body = in_str & !real_quotes;
            let strictly_outside = !(in_str | real_quotes);
            let nl_mask = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, v_nl)) as u32;
            if (inside_body & nl_mask) != 0 || (bslash_mask & strictly_outside) != 0 {
                return is_jsonc_candidate_scalar(bytes);
            }

            let slash_out =
                (_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, v_slash)) as u32) & strictly_outside;
            if slash_out != 0 {
                let mut sm = slash_out;
                while sm != 0 {
                    let pos = i + sm.trailing_zeros() as usize;
                    if pos + 1 < len && (bytes[pos + 1] == b'/' || bytes[pos + 1] == b'*') {
                        return true;
                    }
                    sm &= sm.wrapping_sub(1);
                }
            }

            let close_out = (_mm256_movemask_epi8(_mm256_or_si256(
                _mm256_cmpeq_epi8(v, v_rbrace),
                _mm256_cmpeq_epi8(v, v_rbrack),
            )) as u32)
                & strictly_outside;
            let comma_out =
                (_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, v_comma)) as u32) & strictly_outside;
            let mut ws_cached: Option<u32> = None;
            if close_out != 0 {
                let ws_mask = *ws_cached.get_or_insert_with(|| {
                    (_mm256_movemask_epi8(_mm256_or_si256(
                        _mm256_or_si256(_mm256_cmpeq_epi8(v, v_sp), _mm256_cmpeq_epi8(v, v_tab)),
                        _mm256_cmpeq_epi8(v, v_cr),
                    )) as u32)
                        | nl_mask
                });
                let mut cm = close_out;
                while cm != 0 {
                    let lane = cm.trailing_zeros() as usize;
                    let before = (!ws_mask) & ((1u32 << lane) - 1);
                    if before != 0 {
                        let prev_rel = 31 - (before.leading_zeros() as usize);
                        if bytes[i + prev_rel] == b',' {
                            return true;
                        }
                    } else if last_was_comma {
                        return true;
                    }
                    cm &= cm.wrapping_sub(1);
                }
            }
            if !next_in_string {
                if comma_out != 0 || last_was_comma {
                    let ws_mask = *ws_cached.get_or_insert_with(|| {
                        (_mm256_movemask_epi8(_mm256_or_si256(
                            _mm256_or_si256(
                                _mm256_cmpeq_epi8(v, v_sp),
                                _mm256_cmpeq_epi8(v, v_tab),
                            ),
                            _mm256_cmpeq_epi8(v, v_cr),
                        )) as u32)
                            | nl_mask
                    });
                    let non_ws = !ws_mask;
                    if non_ws != 0 {
                        let last_rel = 31 - (non_ws.leading_zeros() as usize);
                        last_was_comma = bytes[i + last_rel] == b',';
                    }
                }
            } else {
                last_was_comma = false;
            }
            in_string = next_in_string;
            prev_esc = if next_in_string { next_esc } else { false };
            i += 32;
        }
        let mut last_sig = if last_was_comma { b',' } else { 0u8 };
        if in_string {
            if prev_esc {
                i = i.saturating_add(1);
            }
            while i < len {
                let Some(rel) = find_str_stop_swar(&bytes[i..]) else {
                    return false;
                };
                i += rel;
                match bytes[i] {
                    b'\\' => i = i.saturating_add(2),
                    _ => {
                        i += 1;
                        break;
                    }
                }
            }
            last_sig = b'"';
        }
        while i < len {
            match bytes[i] {
                b' ' | b'\t' | b'\n' | b'\r' => i += 1,
                b'"' => {
                    i += 1;
                    while i < len {
                        let Some(rel) = find_str_stop_swar(&bytes[i..]) else {
                            return false;
                        };
                        i += rel;
                        match bytes[i] {
                            b'\\' => i = i.saturating_add(2),
                            _ => {
                                i += 1;
                                break;
                            }
                        }
                    }
                    last_sig = b'"';
                }
                b'/' if i + 1 < len && (bytes[i + 1] == b'/' || bytes[i + 1] == b'*') => {
                    return true;
                }
                b'}' | b']' if last_sig == b',' => return true,
                b => {
                    last_sig = b;
                    i += 1;
                }
            }
        }
        false
    }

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
fn advance_clean_mask64(
    buf: &[u8],
    base: usize,
    count: usize,
    ws_mask: u64,
    prev_sig: &mut Option<u8>,
    last_sig: &mut Option<(usize, u8)>,
) {
    let valid_mask = if count == 64 {
        u64::MAX
    } else {
        (1u64 << count) - 1
    };
    let non_ws = (!ws_mask) & valid_mask;
    if non_ws != 0 {
        let last_rel = 63 - (non_ws.leading_zeros() as usize);
        let rem = non_ws & !(1u64 << last_rel);
        *prev_sig = if rem != 0 {
            let prev_rel = 63 - (rem.leading_zeros() as usize);
            Some(buf[base + prev_rel])
        } else {
            last_sig.map(|(_, ch)| ch)
        };
        *last_sig = Some((base + last_rel, buf[base + last_rel]));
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

/// Shared 32-byte SIMD JSONC stripper loop used by ARM64 NEON and WebAssembly `simd128`.
#[allow(dead_code)]
#[inline(always)]
fn strip_jsonc_simd32(
    buf: &mut [u8],
    mut outer32: impl FnMut(*const u8) -> (u32, u32),
    mut str_stop32: impl FnMut(*const u8) -> u32,
    mut crlf32: impl FnMut(*const u8) -> u32,
) -> Result<(), JsonParseError> {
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

    let mut prev_sig: Option<u8> = None;
    let mut last_sig: Option<(usize, u8)> = None;

    while i < len {
        while i + 32 <= len {
            let (stop_mask, ws_mask) = outer32(unsafe { buf.as_ptr().add(i) });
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
                        let m = str_stop32(unsafe { buf.as_ptr().add(at) });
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
                    let m = crlf32(unsafe { buf.as_ptr().add(at) });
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

/// Shared 32-byte branchless `prefix_xor` `is_jsonc_candidate` loop for NEON and WASM `simd128`.
#[allow(dead_code)]
#[inline(always)]
fn is_jsonc_candidate_simd32(
    bytes: &[u8],
    mut classify32: impl FnMut(*const u8) -> (u32, u32, u32, u32, u32, u32, u32),
) -> bool {
    let len = bytes.len();
    let mut i = 0usize;
    let mut in_string = false;
    let mut prev_esc = false;
    let mut last_was_comma = false;

    while i + 32 <= len {
        let (quote_mask, bslash_mask, nl_mask, slash_mask, close_mask, comma_mask, ws_no_nl) =
            classify32(unsafe { bytes.as_ptr().add(i) });
        let (real_quotes, next_esc) = if bslash_mask == 0 && !prev_esc {
            (quote_mask, false)
        } else {
            let eff_bs = bslash_mask & !u32::from(prev_esc);
            let starts = eff_bs & !(eff_bs << 1);
            let (even_c, _) = eff_bs.overflowing_add(starts & 0x5555_5555);
            let (odd_c, n_esc) = eff_bs.overflowing_add(starts & 0xAAAA_AAAA);
            let escaped_non_bs = u32::from(prev_esc)
                | ((even_c & !eff_bs) & 0xAAAA_AAAA)
                | ((odd_c & !eff_bs) & 0x5555_5555);
            (quote_mask & !escaped_non_bs, n_esc)
        };
        let mut in_str = prefix_xor_u32(real_quotes);
        if in_string {
            in_str = !in_str;
        }
        let next_in_string = (in_str >> 31) != 0;
        let inside_body = in_str & !real_quotes;
        let strictly_outside = !(in_str | real_quotes);
        if (inside_body & nl_mask) != 0 || (bslash_mask & strictly_outside) != 0 {
            return is_jsonc_candidate_scalar(bytes);
        }

        let slash_out = slash_mask & strictly_outside;
        if slash_out != 0 {
            let mut sm = slash_out;
            while sm != 0 {
                let pos = i + sm.trailing_zeros() as usize;
                if pos + 1 < len && (bytes[pos + 1] == b'/' || bytes[pos + 1] == b'*') {
                    return true;
                }
                sm &= sm.wrapping_sub(1);
            }
        }

        let close_out = close_mask & strictly_outside;
        let comma_out = comma_mask & strictly_outside;
        let ws_mask = ws_no_nl | nl_mask;
        if close_out != 0 {
            let mut cm = close_out;
            while cm != 0 {
                let lane = cm.trailing_zeros() as usize;
                let before = (!ws_mask) & ((1u32 << lane) - 1);
                if before != 0 {
                    let prev_rel = 31 - (before.leading_zeros() as usize);
                    if bytes[i + prev_rel] == b',' {
                        return true;
                    }
                } else if last_was_comma {
                    return true;
                }
                cm &= cm.wrapping_sub(1);
            }
        }
        if !next_in_string {
            if comma_out != 0 || last_was_comma {
                let non_ws = !ws_mask;
                if non_ws != 0 {
                    let last_rel = 31 - (non_ws.leading_zeros() as usize);
                    last_was_comma = bytes[i + last_rel] == b',';
                }
            }
        } else {
            last_was_comma = false;
        }
        in_string = next_in_string;
        prev_esc = if next_in_string { next_esc } else { false };
        i += 32;
    }

    let mut last_sig = if last_was_comma { b',' } else { 0u8 };
    if in_string {
        if prev_esc {
            i = i.saturating_add(1);
        }
        while i < len {
            let Some(rel) = find_str_stop_swar(&bytes[i..]) else {
                return false;
            };
            i += rel;
            match bytes[i] {
                b'\\' => i = i.saturating_add(2),
                _ => {
                    i += 1;
                    break;
                }
            }
        }
        last_sig = b'"';
    }
    while i < len {
        match bytes[i] {
            b' ' | b'\t' | b'\n' | b'\r' => i += 1,
            b'"' => {
                i += 1;
                while i < len {
                    let Some(rel) = find_str_stop_swar(&bytes[i..]) else {
                        return false;
                    };
                    i += rel;
                    match bytes[i] {
                        b'\\' => i = i.saturating_add(2),
                        _ => {
                            i += 1;
                            break;
                        }
                    }
                }
                last_sig = b'"';
            }
            b'/' if i + 1 < len && (bytes[i + 1] == b'/' || bytes[i + 1] == b'*') => {
                return true;
            }
            b'}' | b']' if last_sig == b',' => return true,
            b => {
                last_sig = b;
                i += 1;
            }
        }
    }
    false
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod neon_jsonc {
    use super::*;
    use core::arch::aarch64::*;

    const BIT_WEIGHTS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];

    #[inline(always)]
    unsafe fn mask16(m: uint8x16_t, weights: uint8x16_t) -> u32 {
        unsafe {
            let w = vandq_u8(m, weights);
            u32::from(vaddv_u8(vget_low_u8(w))) | (u32::from(vaddv_u8(vget_high_u8(w))) << 8)
        }
    }

    #[inline(always)]
    unsafe fn mask32(m0: uint8x16_t, m1: uint8x16_t, weights: uint8x16_t) -> u32 {
        unsafe { mask16(m0, weights) | (mask16(m1, weights) << 16) }
    }

    pub(super) unsafe fn strip_jsonc_neon(buf: &mut [u8]) -> Result<(), JsonParseError> {
        unsafe {
            let weights = vld1q_u8(BIT_WEIGHTS.as_ptr());
            let lo_tbl = vld1q_u8(JSONC_LO_TBL.as_ptr());
            let hi_tbl = vld1q_u8(JSONC_HI_TBL.as_ptr());
            let v0f = vdupq_n_u8(0x0F);
            let v_stop = vdupq_n_u8(0x07);
            let v_ws = vdupq_n_u8(0x18);
            let v_q = vdupq_n_u8(b'"');
            let v_bs = vdupq_n_u8(b'\\');
            let v_nl = vdupq_n_u8(b'\n');
            let v_cr = vdupq_n_u8(b'\r');

            strip_jsonc_simd32(
                buf,
                |p| {
                    let (v0, v1) = (vld1q_u8(p), vld1q_u8(p.add(16)));
                    let c0 = vandq_u8(
                        vqtbl1q_u8(lo_tbl, vandq_u8(v0, v0f)),
                        vqtbl1q_u8(hi_tbl, vshrq_n_u8::<4>(v0)),
                    );
                    let c1 = vandq_u8(
                        vqtbl1q_u8(lo_tbl, vandq_u8(v1, v0f)),
                        vqtbl1q_u8(hi_tbl, vshrq_n_u8::<4>(v1)),
                    );
                    (
                        mask32(vtstq_u8(c0, v_stop), vtstq_u8(c1, v_stop), weights),
                        mask32(vtstq_u8(c0, v_ws), vtstq_u8(c1, v_ws), weights),
                    )
                },
                |p| {
                    let (v0, v1) = (vld1q_u8(p), vld1q_u8(p.add(16)));
                    let m0 = vorrq_u8(
                        vorrq_u8(vceqq_u8(v0, v_q), vceqq_u8(v0, v_bs)),
                        vceqq_u8(v0, v_nl),
                    );
                    let m1 = vorrq_u8(
                        vorrq_u8(vceqq_u8(v1, v_q), vceqq_u8(v1, v_bs)),
                        vceqq_u8(v1, v_nl),
                    );
                    mask32(m0, m1, weights)
                },
                |p| {
                    let (v0, v1) = (vld1q_u8(p), vld1q_u8(p.add(16)));
                    let m0 = vorrq_u8(vceqq_u8(v0, v_nl), vceqq_u8(v0, v_cr));
                    let m1 = vorrq_u8(vceqq_u8(v1, v_nl), vceqq_u8(v1, v_cr));
                    mask32(m0, m1, weights)
                },
            )
        }
    }

    pub(super) unsafe fn is_jsonc_candidate_neon(bytes: &[u8]) -> bool {
        unsafe {
            let weights = vld1q_u8(BIT_WEIGHTS.as_ptr());
            let lo_tbl = vld1q_u8(JSONC_LO_TBL.as_ptr());
            let hi_tbl = vld1q_u8(JSONC_HI_TBL.as_ptr());
            let v0f = vdupq_n_u8(0x0F);
            let v_nl_bit = vdupq_n_u8(0x01);
            let v_close_bit = vdupq_n_u8(0x04);
            let v_ws_bit = vdupq_n_u8(0x18);
            let v_q = vdupq_n_u8(b'"');
            let v_bs = vdupq_n_u8(b'\\');
            let v_sl = vdupq_n_u8(b'/');
            let v_cm = vdupq_n_u8(b',');

            is_jsonc_candidate_simd32(bytes, |p| {
                let (v0, v1) = (vld1q_u8(p), vld1q_u8(p.add(16)));
                let c0 = vandq_u8(
                    vqtbl1q_u8(lo_tbl, vandq_u8(v0, v0f)),
                    vqtbl1q_u8(hi_tbl, vshrq_n_u8::<4>(v0)),
                );
                let c1 = vandq_u8(
                    vqtbl1q_u8(lo_tbl, vandq_u8(v1, v0f)),
                    vqtbl1q_u8(hi_tbl, vshrq_n_u8::<4>(v1)),
                );
                (
                    mask32(vceqq_u8(v0, v_q), vceqq_u8(v1, v_q), weights),
                    mask32(vceqq_u8(v0, v_bs), vceqq_u8(v1, v_bs), weights),
                    mask32(vtstq_u8(c0, v_nl_bit), vtstq_u8(c1, v_nl_bit), weights),
                    mask32(vceqq_u8(v0, v_sl), vceqq_u8(v1, v_sl), weights),
                    mask32(
                        vtstq_u8(c0, v_close_bit),
                        vtstq_u8(c1, v_close_bit),
                        weights,
                    ),
                    mask32(vceqq_u8(v0, v_cm), vceqq_u8(v1, v_cm), weights),
                    mask32(vtstq_u8(c0, v_ws_bit), vtstq_u8(c1, v_ws_bit), weights),
                )
            })
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm_jsonc {
    use super::*;
    use core::arch::wasm32::*;

    #[inline(always)]
    fn mask32(m0: v128, m1: v128) -> u32 {
        u32::from(u8x16_bitmask(m0)) | (u32::from(u8x16_bitmask(m1)) << 16)
    }

    pub(super) unsafe fn strip_jsonc_wasm(buf: &mut [u8]) -> Result<(), JsonParseError> {
        unsafe {
            let lo_tbl = v128_load(JSONC_LO_TBL.as_ptr() as _);
            let hi_tbl = v128_load(JSONC_HI_TBL.as_ptr() as _);
            let v0f = u8x16_splat(0x0F);
            let v_zero = u8x16_splat(0);
            let v_stop = u8x16_splat(0x07);
            let v_ws = u8x16_splat(0x18);
            let v_q = u8x16_splat(b'"');
            let v_bs = u8x16_splat(b'\\');
            let v_nl = u8x16_splat(b'\n');
            let v_cr = u8x16_splat(b'\r');

            strip_jsonc_simd32(
                buf,
                |p| {
                    let (v0, v1) = (v128_load(p as _), v128_load(p.add(16) as _));
                    let c0 = v128_and(
                        u8x16_swizzle(lo_tbl, v128_and(v0, v0f)),
                        u8x16_swizzle(hi_tbl, u8x16_shr(v0, 4)),
                    );
                    let c1 = v128_and(
                        u8x16_swizzle(lo_tbl, v128_and(v1, v0f)),
                        u8x16_swizzle(hi_tbl, u8x16_shr(v1, 4)),
                    );
                    (
                        mask32(
                            u8x16_gt(v128_and(c0, v_stop), v_zero),
                            u8x16_gt(v128_and(c1, v_stop), v_zero),
                        ),
                        mask32(
                            u8x16_gt(v128_and(c0, v_ws), v_zero),
                            u8x16_gt(v128_and(c1, v_ws), v_zero),
                        ),
                    )
                },
                |p| {
                    let (v0, v1) = (v128_load(p as _), v128_load(p.add(16) as _));
                    let m0 = v128_or(
                        v128_or(u8x16_eq(v0, v_q), u8x16_eq(v0, v_bs)),
                        u8x16_eq(v0, v_nl),
                    );
                    let m1 = v128_or(
                        v128_or(u8x16_eq(v1, v_q), u8x16_eq(v1, v_bs)),
                        u8x16_eq(v1, v_nl),
                    );
                    mask32(m0, m1)
                },
                |p| {
                    let (v0, v1) = (v128_load(p as _), v128_load(p.add(16) as _));
                    let m0 = v128_or(u8x16_eq(v0, v_nl), u8x16_eq(v0, v_cr));
                    let m1 = v128_or(u8x16_eq(v1, v_nl), u8x16_eq(v1, v_cr));
                    mask32(m0, m1)
                },
            )
        }
    }

    pub(super) unsafe fn is_jsonc_candidate_wasm(bytes: &[u8]) -> bool {
        unsafe {
            let lo_tbl = v128_load(JSONC_LO_TBL.as_ptr() as _);
            let hi_tbl = v128_load(JSONC_HI_TBL.as_ptr() as _);
            let v0f = u8x16_splat(0x0F);
            let v_zero = u8x16_splat(0);
            let v_nl_bit = u8x16_splat(0x01);
            let v_close_bit = u8x16_splat(0x04);
            let v_ws_bit = u8x16_splat(0x18);
            let v_q = u8x16_splat(b'"');
            let v_bs = u8x16_splat(b'\\');
            let v_sl = u8x16_splat(b'/');
            let v_cm = u8x16_splat(b',');

            is_jsonc_candidate_simd32(bytes, |p| {
                let (v0, v1) = (v128_load(p as _), v128_load(p.add(16) as _));
                let c0 = v128_and(
                    u8x16_swizzle(lo_tbl, v128_and(v0, v0f)),
                    u8x16_swizzle(hi_tbl, u8x16_shr(v0, 4)),
                );
                let c1 = v128_and(
                    u8x16_swizzle(lo_tbl, v128_and(v1, v0f)),
                    u8x16_swizzle(hi_tbl, u8x16_shr(v1, 4)),
                );
                (
                    mask32(u8x16_eq(v0, v_q), u8x16_eq(v1, v_q)),
                    mask32(u8x16_eq(v0, v_bs), u8x16_eq(v1, v_bs)),
                    mask32(
                        u8x16_gt(v128_and(c0, v_nl_bit), v_zero),
                        u8x16_gt(v128_and(c1, v_nl_bit), v_zero),
                    ),
                    mask32(u8x16_eq(v0, v_sl), u8x16_eq(v1, v_sl)),
                    mask32(
                        u8x16_gt(v128_and(c0, v_close_bit), v_zero),
                        u8x16_gt(v128_and(c1, v_close_bit), v_zero),
                    ),
                    mask32(u8x16_eq(v0, v_cm), u8x16_eq(v1, v_cm)),
                    mask32(
                        u8x16_gt(v128_and(c0, v_ws_bit), v_zero),
                        u8x16_gt(v128_and(c1, v_ws_bit), v_zero),
                    ),
                )
            })
        }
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
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if buf.len() >= 64 && crate::detect::avx512bw() && crate::detect::bmi2_popcnt() {
        // SAFETY: runtime CPUID verified AVX-512F + AVX-512BW + BMI1 + BMI2 + LZCNT + POPCNT.
        return unsafe { x86_jsonc::strip_jsonc_avx512(buf) };
    }
    #[cfg(all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ))]
    if buf.len() >= 32 && crate::detect::avx2() && crate::detect::bmi2_popcnt() {
        // SAFETY: runtime CPUID verified AVX2 + BMI1 + BMI2 + LZCNT + POPCNT.
        return unsafe { x86_jsonc::strip_jsonc_avx2(buf) };
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if buf.len() >= 32 {
        return unsafe { neon_jsonc::strip_jsonc_neon(buf) };
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if buf.len() >= 32 {
        return unsafe { wasm_jsonc::strip_jsonc_wasm(buf) };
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
    if bytes.is_empty() {
        return false;
    }
    if bytes.len() >= 3 && bytes[0] == 0xEF && bytes[1] == 0xBB && bytes[2] == 0xBF {
        return true;
    }
    let first = bytes[0];
    if !matches!(first, b' ' | b'\t' | b'\n' | b'\r') {
        return first == b'/';
    }
    let i = crate::byte_scan::skip_ws(bytes, 0);
    i < bytes.len() && bytes[i] == b'/'
}

/// Scan `bytes` outside JSON string literals for JSONC features (BOM, `//`, `/*`, or
/// trailing commas `,}` / `,]`). Dispatches AVX-512BW (64 B/iter), AVX2 (32 B/iter),
/// ARM64 NEON (32 B/iter), WASM `simd128` (32 B/iter), or scalar/SWAR at runtime.
pub fn is_jsonc_candidate(bytes: &[u8]) -> bool {
    if has_leading_jsonc(bytes) {
        return true;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if bytes.len() >= 64 && crate::detect::avx512bw() && crate::detect::bmi2_popcnt() {
        // SAFETY: runtime CPUID verified AVX-512F + AVX-512BW + BMI1 + BMI2 + LZCNT + POPCNT.
        return unsafe { x86_jsonc::is_jsonc_candidate_avx512(bytes) };
    }
    #[cfg(all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ))]
    if bytes.len() >= 32 && crate::detect::avx2() && crate::detect::bmi2_popcnt() {
        // SAFETY: runtime CPUID verified AVX2 + BMI1 + BMI2 + LZCNT + POPCNT.
        return unsafe { x86_jsonc::is_jsonc_candidate_avx2(bytes) };
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if bytes.len() >= 32 {
        return unsafe { neon_jsonc::is_jsonc_candidate_neon(bytes) };
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if bytes.len() >= 32 {
        return unsafe { wasm_jsonc::is_jsonc_candidate_wasm(bytes) };
    }
    is_jsonc_candidate_scalar(bytes)
}

fn is_jsonc_candidate_scalar(bytes: &[u8]) -> bool {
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
                        b'\\' => i = i.saturating_add(2),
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
        let step1 = set_jsonc_field(src, "host", "\"127.0.0.1\"").unwrap();
        assert!(step1.contains("\"port\": 8080, // inline comment without comma"));
        assert!(step1.contains("  \"host\": \"127.0.0.1\"\n}"));
        assert!(step1.starts_with("\u{feff}// Top config comment\n"));

        let step2 = set_jsonc_field(&step1, "port", "9090").unwrap();
        assert!(
            step2.contains("// Port setting\n  \"port\": 9090, // inline comment without comma")
        );

        let step3 = remove_jsonc_field(&step2, "host").unwrap();
        assert!(
            step3.contains("// Port setting\n  \"port\": 9090 // inline comment without comma")
        );
        let plain = strip_jsonc(&step3).unwrap();
        let tape = parse_tape(&plain).unwrap();
        assert_eq!(tape.root().get("port").and_then(|v| v.as_i64()), Some(9090));
        assert!(tape.root().get("host").is_none());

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

    #[test]
    fn avx512_strip_and_is_jsonc_candidate_match_scalar_oracle() {
        let base_doc = alloc::format!(
            "\u{feff}// lead comment with 70 chars: {}\n{{\n  \"url\": \"https://example.com/*not_comment*/\\\"quoted\\\"\",\n  /* multi-block comment spanning >140 bytes:\n     {}\n     second line with *star* inside\n  */\n  \"arr\": [1, 2, 3, /* inline */ ],\n  \"bad_commas\": [1,,],\n  \"tail\": \"{}\",\n}}\n",
            "x".repeat(70),
            "y".repeat(140),
            "z".repeat(80),
        );
        for pad in 0..70usize {
            let doc = alloc::format!("{}{}", " ".repeat(pad), &base_doc[3..]);
            let mut scalar = doc.as_bytes().to_vec();
            strip_jsonc_scalar(&mut scalar).unwrap();

            let mut dispatched = doc.as_bytes().to_vec();
            strip_jsonc_in_place(&mut dispatched).unwrap();
            assert_eq!(dispatched, scalar, "dispatch mismatch at pad={pad}");

            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            if crate::detect::avx512bw() && crate::detect::bmi2_popcnt() {
                let mut avx512 = doc.as_bytes().to_vec();
                unsafe { x86_jsonc::strip_jsonc_avx512(&mut avx512) }.unwrap();
                assert_eq!(avx512, scalar, "avx512 mismatch at pad={pad}");
            }
            #[cfg(all(
                any(target_arch = "x86_64", target_arch = "x86"),
                target_feature = "sse2"
            ))]
            if crate::detect::avx2() && crate::detect::bmi2_popcnt() {
                let mut avx2 = doc.as_bytes().to_vec();
                unsafe { x86_jsonc::strip_jsonc_avx2(&mut avx2) }.unwrap();
                assert_eq!(avx2, scalar, "avx2 mismatch at pad={pad}");
            }
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            {
                let mut neon = doc.as_bytes().to_vec();
                unsafe { neon_jsonc::strip_jsonc_neon(&mut neon) }.unwrap();
                assert_eq!(neon, scalar, "neon mismatch at pad={pad}");
            }
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            {
                let mut wasm = doc.as_bytes().to_vec();
                unsafe { wasm_jsonc::strip_jsonc_wasm(&mut wasm) }.unwrap();
                assert_eq!(wasm, scalar, "wasm mismatch at pad={pad}");
            }
        }

        let unterm = alloc::format!("{{\n  \"a\": 1,\n  /* {} \n  still open", "q".repeat(130));
        let err_scalar = strip_jsonc_scalar(&mut unterm.as_bytes().to_vec()).unwrap_err();
        let err_disp = strip_jsonc_in_place(&mut unterm.as_bytes().to_vec()).unwrap_err();
        assert_eq!(err_disp, err_scalar);

        let cases = [
            alloc::format!(
                "{{\"url\":\"https://a/b/*c*/\",\"pad\":\"{}\",\"n\":123}}",
                "p".repeat(140)
            ),
            alloc::format!("{{\"pad\":\"{}\",\"arr\":[1,2,]}}", "p".repeat(140)),
            alloc::format!("{{\"pad\":\"{}\", /* mid */ \"k\":1}}", "p".repeat(140)),
            alloc::format!(
                "{{\"unclosed\":\"{}\n// comment after newline}}",
                "p".repeat(140)
            ),
        ];
        for c in &cases {
            for pad in [0usize, 1, 15, 31, 32, 33, 63, 64, 65] {
                let s = alloc::format!("{}{c}", " ".repeat(pad));
                let b = s.as_bytes();
                let exp = is_jsonc_candidate_scalar(b);
                assert_eq!(is_jsonc_candidate(b), exp, "candidate dispatch pad={pad}");
                #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
                if crate::detect::avx512bw() && crate::detect::bmi2_popcnt() {
                    assert_eq!(unsafe { x86_jsonc::is_jsonc_candidate_avx512(b) }, exp);
                }
                #[cfg(all(
                    any(target_arch = "x86_64", target_arch = "x86"),
                    target_feature = "sse2"
                ))]
                if crate::detect::avx2() && crate::detect::bmi2_popcnt() {
                    assert_eq!(unsafe { x86_jsonc::is_jsonc_candidate_avx2(b) }, exp);
                }
                #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                assert_eq!(unsafe { neon_jsonc::is_jsonc_candidate_neon(b) }, exp);
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                assert_eq!(unsafe { wasm_jsonc::is_jsonc_candidate_wasm(b) }, exp);
            }
        }
    }
}
