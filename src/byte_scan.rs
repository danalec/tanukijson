// SPDX-License-Identifier: AGPL-3.0-only

//! High-speed SIMD/SWAR byte-walking helpers shared by stream parsing, `RawValue`, and Stage-1/Tier-1 windows.

#[inline(always)]
fn swar_eq8(w: u64, c: u8) -> u64 {
    let x = w ^ (0x0101_0101_0101_0101u64 * u64::from(c));
    let low = (x & 0x7F7F_7F7F_7F7F_7F7F).wrapping_add(0x7F7F_7F7F_7F7F_7F7F);
    !(low | x | 0x7F7F_7F7F_7F7F_7F7F)
}

#[inline(always)]
const fn is_ws_byte(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r')
}

/// Advance `i` past ASCII JSON whitespace (`' '`, `'\t'`, `'\n'`, `'\r'`).
#[inline]
pub(super) fn skip_ws(bytes: &[u8], mut i: usize) -> usize {
    #[cfg(target_endian = "little")]
    while i + 8 <= bytes.len() && is_ws_byte(bytes[i]) {
        let w = u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap());
        let ws = swar_eq8(w, b' ') | swar_eq8(w, b'\t') | swar_eq8(w, b'\n') | swar_eq8(w, b'\r');
        let non_ws = !ws & 0x8080_8080_8080_8080;
        if non_ws != 0 {
            return i + (non_ws.trailing_zeros() >> 3) as usize;
        }
        i += 8;
    }
    while i < bytes.len() && is_ws_byte(bytes[i]) {
        i += 1;
    }
    i
}

/// Skip a JSON string starting at opening quote `bytes[i] == b'"'`, resuming SWAR after escapes.
#[inline]
pub(super) fn skip_string(bytes: &[u8], mut i: usize) -> Option<usize> {
    i += 1;
    loop {
        #[cfg(target_endian = "little")]
        while i + 8 <= bytes.len() {
            let w = u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap());
            let m = swar_eq8(w, b'"') | swar_eq8(w, b'\\');
            if m != 0 {
                let off = (m.trailing_zeros() >> 3) as usize;
                let pos = i + off;
                if bytes[pos] == b'"' {
                    return Some(pos + 1);
                }
                i = pos.checked_add(2)?;
                continue;
            }
            i += 8;
        }
        if i >= bytes.len() {
            return None;
        }
        match bytes[i] {
            b'\\' => i += 2,
            b'"' => return Some(i + 1),
            _ => i += 1,
        }
    }
}

#[inline(always)]
fn skip_container_scalar(bytes: &[u8], mut i: usize, mut depth: isize) -> Option<usize> {
    while i < bytes.len() && depth > 0 {
        match bytes[i] {
            b'"' => i = skip_string(bytes, i)?,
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
    (depth == 0).then_some(i)
}

fn skip_val(bytes: &[u8], mut i: usize, req_delim: bool) -> Option<usize> {
    match *bytes.get(i)? {
        b'{' | b'[' => skip_container_scalar(bytes, i + 1, 1),
        b'"' => skip_string(bytes, i),
        b'-' | b'0'..=b'9' => {
            i += 1;
            while i < bytes.len()
                && matches!(bytes[i], b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-')
            {
                i += 1;
            }
            (!(req_delim && i == bytes.len())).then_some(i)
        }
        b't' => (bytes.get(i..i + 4) == Some(b"true")).then_some(i + 4),
        b'f' => (bytes.get(i..i + 5) == Some(b"false")).then_some(i + 5),
        b'n' => (bytes.get(i..i + 4) == Some(b"null")).then_some(i + 4),
        _ => None,
    }
}

#[inline]
pub(super) fn skip_one_value(bytes: &[u8], i: usize) -> Option<usize> {
    skip_val(bytes, i, false)
}

#[allow(dead_code)]
fn doc_end(bytes: &[u8], req_delim: bool) -> Option<usize> {
    let i = skip_ws(bytes, 0);
    (i < bytes.len()).then(|| skip_val(bytes, i, req_delim).map(|e| skip_ws(bytes, e)))?
}

#[allow(dead_code)]
pub(super) fn find_document_end(bytes: &[u8]) -> Option<usize> {
    doc_end(bytes, true)
}

#[allow(dead_code)]
pub(super) fn find_document_end_finish(bytes: &[u8]) -> Option<usize> {
    doc_end(bytes, false)
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn memchr_newline_avx512(hay: &[u8]) -> Option<usize> {
    use crate::x86_arch::*;
    let (nl, mut i, len, p) = (
        _mm512_set1_epi8(b'\n' as i8),
        0usize,
        hay.len(),
        hay.as_ptr(),
    );
    while i + 64 <= len {
        let m = _mm512_cmpeq_epi8_mask(unsafe { _mm512_loadu_si512(p.add(i) as _) }, nl);
        if m != 0 {
            return Some(i + m.trailing_zeros() as usize);
        }
        i += 64;
    }
    if i < len {
        let rem = len - i;
        let vm = (1u64 << rem) - 1;
        let m =
            _mm512_cmpeq_epi8_mask(unsafe { _mm512_maskz_loadu_epi8(vm, p.add(i) as _) }, nl) & vm;
        if m != 0 {
            return Some(i + m.trailing_zeros() as usize);
        }
    }
    None
}

#[cfg(all(
    any(target_arch = "x86_64", target_arch = "x86"),
    target_feature = "sse2"
))]
#[target_feature(enable = "avx2")]
unsafe fn memchr_newline_avx2(hay: &[u8]) -> Option<usize> {
    use crate::x86_arch::*;
    let (nl, mut i, len, p) = (
        _mm256_set1_epi8(b'\n' as i8),
        0usize,
        hay.len(),
        hay.as_ptr(),
    );
    while i + 32 <= len {
        let m = _mm256_movemask_epi8(_mm256_cmpeq_epi8(
            unsafe { _mm256_loadu_si256(p.add(i) as _) },
            nl,
        )) as u32;
        if m != 0 {
            return Some(i + m.trailing_zeros() as usize);
        }
        i += 32;
    }
    memchr_newline_swar(&hay[i..]).map(|r| i + r)
}

#[inline]
fn memchr_newline_swar(hay: &[u8]) -> Option<usize> {
    let mut i = 0usize;
    #[cfg(target_endian = "little")]
    while i + 8 <= hay.len() {
        let w = u64::from_le_bytes(hay[i..i + 8].try_into().unwrap());
        let m = swar_eq8(w, b'\n');
        if m != 0 {
            return Some(i + (m.trailing_zeros() >> 3) as usize);
        }
        i += 8;
    }
    hay[i..].iter().position(|&b| b == b'\n').map(|p| i + p)
}

/// Find the first `b'\n'` byte in `hay` unconditionally via AVX-512, AVX2, NEON, or SWAR.
#[inline]
pub(crate) fn memchr_newline(hay: &[u8]) -> Option<usize> {
    crate::dispatch_arch! {
        avx512(true) => unsafe { memchr_newline_avx512(hay) },
        avx2(true) => unsafe { memchr_newline_avx2(hay) },
        scalar => memchr_newline_swar(hay),
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx512f,avx512bw,popcnt")]
unsafe fn count_nl_avx512(bytes: &[u8]) -> usize {
    use crate::x86_arch::*;
    let (nl, mut i, mut total, p) = (
        _mm512_set1_epi8(b'\n' as i8),
        0usize,
        0usize,
        bytes.as_ptr(),
    );
    while i + 256 <= bytes.len() {
        let m0 = _mm512_cmpeq_epi8_mask(unsafe { _mm512_loadu_si512(p.add(i) as _) }, nl);
        let m1 = _mm512_cmpeq_epi8_mask(unsafe { _mm512_loadu_si512(p.add(i + 64) as _) }, nl);
        let m2 = _mm512_cmpeq_epi8_mask(unsafe { _mm512_loadu_si512(p.add(i + 128) as _) }, nl);
        let m3 = _mm512_cmpeq_epi8_mask(unsafe { _mm512_loadu_si512(p.add(i + 192) as _) }, nl);
        total += (m0.count_ones() + m1.count_ones() + m2.count_ones() + m3.count_ones()) as usize;
        i += 256;
    }
    while i + 64 <= bytes.len() {
        total += _mm512_cmpeq_epi8_mask(unsafe { _mm512_loadu_si512(p.add(i) as _) }, nl)
            .count_ones() as usize;
        i += 64;
    }
    total + count_nl_swar(&bytes[i..])
}

#[cfg(all(
    any(target_arch = "x86_64", target_arch = "x86"),
    target_feature = "sse2"
))]
#[target_feature(enable = "avx2")]
unsafe fn count_nl_avx2(bytes: &[u8]) -> usize {
    use crate::x86_arch::*;
    let (nl, ones, mut i, mut total, p) = (
        _mm256_set1_epi8(b'\n' as i8),
        _mm256_set1_epi8(1),
        0usize,
        0usize,
        bytes.as_ptr(),
    );
    while i + 32 <= bytes.len() {
        let mut acc = _mm256_setzero_si256();
        let mut rounds = 0usize;
        while i + 32 <= bytes.len() && rounds < 255 {
            let eq = _mm256_and_si256(
                _mm256_cmpeq_epi8(unsafe { _mm256_loadu_si256(p.add(i) as _) }, nl),
                ones,
            );
            acc = _mm256_add_epi8(acc, eq);
            i += 32;
            rounds += 1;
        }
        let s = _mm256_sad_epu8(acc, _mm256_setzero_si256());
        let mut out = [0u64; 4];
        unsafe { _mm256_storeu_si256(out.as_mut_ptr() as _, s) };
        total += (out[0] + out[1] + out[2] + out[3]) as usize;
    }
    total + count_nl_swar(&bytes[i..])
}

fn count_nl_swar(bytes: &[u8]) -> usize {
    let (mut i, mut total) = (0usize, 0usize);
    #[cfg(target_endian = "little")]
    while i + 8 <= bytes.len() {
        let w = u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap());
        total += swar_eq8(w, b'\n').count_ones() as usize;
        i += 8;
    }
    total + bytes[i..].iter().filter(|&&b| b == b'\n').count()
}

/// Count `b'\n'` occurrences across `bytes` via AVX-512, AVX2, or SWAR.
#[allow(dead_code)]
pub fn count_newlines_simd(bytes: &[u8]) -> usize {
    crate::dispatch_arch! {
        avx512(crate::detect::bmi2_popcnt()) => unsafe { count_nl_avx512(bytes) },
        avx2(true) => unsafe { count_nl_avx2(bytes) },
        scalar => count_nl_swar(bytes),
    }
}

#[cfg(any(feature = "tesla", feature = "venturi"))]
#[inline]
pub(crate) fn trim_ndjson_line(line: &[u8]) -> &[u8] {
    let mut s = line.strip_suffix(b"\r").unwrap_or(line);
    while let Some(&b) = s.first()
        && matches!(b, b' ' | b'\t')
    {
        s = &s[1..];
    }
    s
}

#[cfg(any(feature = "tesla", feature = "venturi"))]
#[inline]
pub(crate) fn is_safe_archive_filename(name: &str) -> bool {
    !name.is_empty() && !name.contains("..") && !name.contains(['/', '\\', '\0'])
}

#[cfg(any(feature = "tesla", feature = "venturi"))]
pub(crate) struct ByteCursor<'a>(pub(crate) &'a [u8]);

#[cfg(any(feature = "tesla", feature = "venturi"))]
macro_rules! byte_cursor_le {
    ($($fn_name:ident -> $ty:ty : $sz:literal),+ $(,)?) => {$(
        #[allow(dead_code)]
        #[inline]
        pub(crate) fn $fn_name(&mut self, m: &'static str) -> Result<$ty, &'static str> {
            Ok(<$ty>::from_le_bytes(self.take($sz, m)?.try_into().unwrap()))
        }
    )+};
}

#[cfg(any(feature = "tesla", feature = "venturi"))]
impl<'a> ByteCursor<'a> {
    #[inline]
    pub(crate) fn take(&mut self, n: usize, msg: &'static str) -> Result<&'a [u8], &'static str> {
        let (h, t) = self.0.split_at_checked(n).ok_or(msg)?;
        self.0 = t;
        Ok(h)
    }
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn u8(&mut self, m: &'static str) -> Result<u8, &'static str> {
        Ok(self.take(1, m)?[0])
    }
    byte_cursor_le!(u16 -> u16 : 2, u32 -> u32 : 4, u64 -> u64 : 8, u128 -> u128 : 16);
    #[allow(dead_code)]
    pub(crate) fn str(&mut self, m: &'static str) -> Result<alloc::string::String, &'static str> {
        let len = self.u32(m)? as usize;
        alloc::string::String::from_utf8(self.take(len, m)?.to_vec())
            .map_err(|_| "invalid utf8 in metadata")
    }
}
