// SPDX-License-Identifier: AGPL-3.0-only

//! SIMD prefilter, `memchr_newline`, and `memrchr_newline`.
use super::ngram::RANK;
use std::vec::Vec;

pub(crate) const JSON_PREFILTER_RANK: [u8; 256] = {
    let mut r = RANK;
    let penalize = b"\":,{}[] \n\r\t";
    let mut i = 0;
    while i < penalize.len() {
        r[penalize[i] as usize] = 255;
        i += 1;
    }
    r
};
/// Find the first occurrence of `needle` in `hay` using runtime SIMD dispatch.
#[inline]
pub fn memchr_byte(hay: &[u8], needle: u8) -> Option<usize> {
    crate::dispatch_arch!(
        avx512(hay.len() >= 64) => unsafe { x86::memchr_byte_avx512(hay, needle) },
        avx2(hay.len() >= 32) => unsafe { x86::memchr_byte_avx2(hay, needle) },
        sse(hay.len() >= 16) => unsafe { x86::memchr_byte_sse2(hay, needle) },
        neon(hay.len() >= 16) => neon_p::memchr_byte(hay, needle),
        wasm(hay.len() >= 16) => wasm_p::memchr_byte(hay, needle),
        scalar => hay.iter().position(|&b| b == needle),
    )
}
/// Count `b'\n'` bytes using AVX-512BW / AVX2 / SSE2 / NEON / WASM / SWAR popcount.
#[inline]
pub fn count_newlines_simd(bytes: &[u8]) -> usize {
    crate::byte_scan::count_newlines_simd(bytes)
}
#[inline]
pub fn memchr_newline(hay: &[u8]) -> Option<usize> {
    memchr_byte(hay, b'\n')
}
#[inline]
pub(crate) fn memrchr_newline(hay: &[u8]) -> Option<usize> {
    crate::dispatch_arch!(
        avx512(hay.len() >= 64) => unsafe { x86::memrchr_nl_avx512(hay) },
        avx2(hay.len() >= 32) => unsafe { x86::memrchr_nl_avx2(hay) },
        sse(hay.len() >= 16) => unsafe { x86::memrchr_nl_sse2(hay) },
        neon(hay.len() >= 16) => neon_p::memrchr_nl(hay),
        scalar => memrchr_nl_swar(hay),
    )
}
#[inline]
fn memrchr_nl_swar(hay: &[u8]) -> Option<usize> {
    let mut i = hay.len();
    #[cfg(target_endian = "little")]
    while i >= 8 {
        let x = u64::from_le_bytes(hay[i - 8..i].try_into().unwrap()) ^ 0x0A0A_0A0A_0A0A_0A0A;
        let m = x.wrapping_sub(0x0101_0101_0101_0101) & !x & 0x8080_8080_8080_8080;
        if m != 0 {
            return Some(i - 1 - (m.leading_zeros() >> 3) as usize);
        }
        i -= 8;
    }
    hay[..i].iter().rposition(|&b| b == b'\n')
}
#[allow(unused_macros)]
macro_rules! def_is_ascii {
    ($bytes:expr, $w:expr, $vec:ty, $zero:expr, $load:ident, $or:ident, $has_na:expr) => {
        unsafe {
            let (mut acc, mut at, ptr): ($vec, usize, *const u8) = ($zero, 0, $bytes.as_ptr());
            while at + ($w * 4) <= $bytes.len() {
                let p = ptr.add(at);
                let c = $or(
                    $or($load(p as _), $load(p.add($w) as _)),
                    $or($load(p.add($w * 2) as _), $load(p.add($w * 3) as _)),
                );
                if $has_na(c) {
                    return false;
                }
                at += $w * 4;
            }
            while at + $w <= $bytes.len() {
                acc = $or(acc, $load(ptr.add(at) as _));
                at += $w;
            }
            if at < $bytes.len() {
                acc = $or(acc, $load(ptr.add($bytes.len() - $w) as _));
            }
            !$has_na(acc)
        }
    };
}
#[allow(unused_macros)]
macro_rules! def_find_simd {
    ($pf:expr, $hay:expr, $w:expr, $sp:ident, $ld:ident, $eq:ident, $and:ident, $mm:expr) => {
        unsafe {
            let (limit, mut at, ptr) = ($hay.len() - $pf.idx0.max($pf.idx1), 0usize, $hay.as_ptr());
            let (k0, k1, p0, p1) = (
                $sp($pf.b0 as _),
                $sp($pf.b1 as _),
                ptr.add($pf.idx0),
                ptr.add($pf.idx1),
            );
            while at + $w <= limit {
                let m = $mm($and(
                    $eq($ld(p0.add(at) as _), k0),
                    $eq($ld(p1.add(at) as _), k1),
                ));
                if let Some(hit) = $pf.confirm_mask($hay, at, u64::from(m)) {
                    return Some(hit);
                }
                at += $w;
            }
            if at < limit {
                let last = limit - $w;
                let m = $mm($and(
                    $eq($ld(p0.add(last) as _), k0),
                    $eq($ld(p1.add(last) as _), k1),
                ));
                return $pf.confirm_mask($hay, last, u64::from(m));
            }
            None
        }
    };
}
crate::x86_sse2! {
mod x86 {
    use super::*;
    use crate::x86_arch::*;
    macro_rules! def_memchr_4x {
        ($name:ident, $feat:literal, $w:expr, $sp:ident, $ld:ident, $eq:ident, $mm:expr) => {
            #[target_feature(enable = $feat)]
            pub(super) unsafe fn $name(hay: &[u8], needle: u8) -> Option<usize> {
                unsafe {
                    let (nl, p0, mut at) = ($sp(needle as i8), hay.as_ptr(), 0usize);
                    if hay.len() >= $w {
                        let m = $mm($eq($ld(p0 as _), nl));
                        if m != 0 { return Some(m.trailing_zeros() as usize); }
                        at = $w;
                    }
                    while at + $w * 4 <= hay.len() {
                        let p = p0.add(at);
                        let (m0, m1, m2, m3) = ($mm($eq($ld(p as _), nl)), $mm($eq($ld(p.add($w) as _), nl)), $mm($eq($ld(p.add($w * 2) as _), nl)), $mm($eq($ld(p.add($w * 3) as _), nl)));
                        if (m0 | m1 | m2 | m3) != 0 {
                            for (off, m) in [(0, m0), ($w, m1), ($w * 2, m2), ($w * 3, m3)] {
                                if m != 0 { return Some(at + off + m.trailing_zeros() as usize); }
                            }
                        }
                        at += $w * 4;
                    }
                    while at + $w <= hay.len() {
                        let m = $mm($eq($ld(p0.add(at) as _), nl));
                        if m != 0 { return Some(at + m.trailing_zeros() as usize); }
                        at += $w;
                    }
                    hay[at..].iter().position(|&b| b == needle).map(|p| at + p)
                }
            }
        };
    }
    #[cfg(target_arch = "x86_64")]
    def_memchr_4x!(memchr_byte_avx512, "avx512f,avx512bw", 64, _mm512_set1_epi8, _mm512_loadu_si512, _mm512_cmpeq_epi8_mask, |m: u64| m);
    def_memchr_4x!(memchr_byte_avx2, "avx2", 32, _mm256_set1_epi8, _mm256_loadu_si256, _mm256_cmpeq_epi8, |v| _mm256_movemask_epi8(v) as u32);
    def_memchr_4x!(memchr_byte_sse2, "sse2", 16, _mm_set1_epi8, _mm_loadu_si128, _mm_cmpeq_epi8, |v| _mm_movemask_epi8(v) as u32);
    macro_rules! def_memrchr_4x {
        ($name:ident, $feat:literal, $w:expr, $bits:expr, $sp:ident, $ld:ident, $eq:ident, $mm:expr) => {
            #[target_feature(enable = $feat)]
            pub(super) unsafe fn $name(hay: &[u8]) -> Option<usize> {
                unsafe {
                    let (nl, p0, mut i) = ($sp(b'\n' as i8), hay.as_ptr(), hay.len());
                    let hit = |end: usize, m: u64| end - 1 - (m.leading_zeros() as usize - (64 - $bits));
                    if i >= $w {
                        let m = $mm($eq($ld(p0.add(i - $w) as _), nl)) as u64;
                        if m != 0 { return Some(hit(i, m)); }
                        i -= $w;
                    }
                    while i >= $w * 4 {
                        let p = p0.add(i);
                        let (m3, m2, m1, m0) = (
                            $mm($eq($ld(p.sub($w) as _), nl)) as u64,
                            $mm($eq($ld(p.sub($w * 2) as _), nl)) as u64,
                            $mm($eq($ld(p.sub($w * 3) as _), nl)) as u64,
                            $mm($eq($ld(p.sub($w * 4) as _), nl)) as u64,
                        );
                        if (m0 | m1 | m2 | m3) != 0 {
                            for (off, m) in [(0, m3), ($w, m2), ($w * 2, m1), ($w * 3, m0)] {
                                if m != 0 { return Some(hit(i - off, m)); }
                            }
                        }
                        i -= $w * 4;
                    }
                    while i >= $w {
                        let m = $mm($eq($ld(p0.add(i - $w) as _), nl)) as u64;
                        if m != 0 { return Some(hit(i, m)); }
                        i -= $w;
                    }
                    memrchr_nl_swar(&hay[..i])
                }
            }
        };
    }
    #[cfg(target_arch = "x86_64")]
    def_memrchr_4x!(memrchr_nl_avx512, "avx512f,avx512bw", 64, 64, _mm512_set1_epi8, _mm512_loadu_si512, _mm512_cmpeq_epi8_mask, |m: u64| m);
    def_memrchr_4x!(memrchr_nl_avx2, "avx2", 32, 32, _mm256_set1_epi8, _mm256_loadu_si256, _mm256_cmpeq_epi8, |v| _mm256_movemask_epi8(v) as u32);
    def_memrchr_4x!(memrchr_nl_sse2, "sse2", 16, 16, _mm_set1_epi8, _mm_loadu_si128, _mm_cmpeq_epi8, |v| (_mm_movemask_epi8(v) as u32) & 0xFFFF);
    macro_rules! def_find_4x_x86 {
        ($name:ident, $feat:literal, $w:expr, $sp:ident, $ld:ident, $eq:ident, $mm:expr) => {
            #[target_feature(enable = $feat)]
            pub(super) unsafe fn $name(pf: &NibblePrefilter, hay: &[u8]) -> Option<usize> {
                unsafe {
                    let (limit, mut at, ptr) = (hay.len() - pf.idx0.max(pf.idx1), 0usize, hay.as_ptr());
                    let (k0, k1, p0, p1) = ($sp(pf.b0 as i8), $sp(pf.b1 as i8), ptr.add(pf.idx0), ptr.add(pf.idx1));
                    let h = |o: usize| -> u64 { u64::from($mm($eq($ld(p0.add(o) as _), k0)) & $mm($eq($ld(p1.add(o) as _), k1))) };
                    while at + $w * 4 <= limit {
                        let (m0, m1, m2, m3) = (h(at), h(at + $w), h(at + $w * 2), h(at + $w * 3));
                        if (m0 | m1 | m2 | m3) != 0 {
                            for (o, m) in [(0, m0), ($w, m1), ($w * 2, m2), ($w * 3, m3)] {
                                if let Some(hit) = pf.confirm_mask(hay, at + o, m) { return Some(hit); }
                            }
                        }
                        at += $w * 4;
                    }
                    while at + $w <= limit {
                        if let Some(hit) = pf.confirm_mask(hay, at, h(at)) { return Some(hit); }
                        at += $w;
                    }
                    if at < limit { return pf.confirm_mask(hay, limit - $w, h(limit - $w)); }
                    None
                }
            }
        };
    }
    #[cfg(target_arch = "x86_64")]
    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw")]
    unsafe fn find_avx512_alignr<const DIFF: i32>(pf: &NibblePrefilter, hay: &[u8], lo_off: usize, b_lo: u8, b_hi: u8) -> Option<usize> {
        unsafe {
            let (limit, mut at, ptr) = (hay.len() - pf.idx0.max(pf.idx1), 0usize, hay.as_ptr().add(lo_off));
            let (k_lo, k_hi) = (_mm512_set1_epi8(b_lo as i8), _mm512_set1_epi8(b_hi as i8));
            if at + 64 <= limit {
                let mut v_cur = _mm512_loadu_si512(ptr as _);
                while at + 128 <= limit {
                    let v_nxt = _mm512_loadu_si512(ptr.add(at + 64) as _);
                    let bridge = _mm512_alignr_epi64::<2>(v_nxt, v_cur);
                    let v_hi = _mm512_alignr_epi8::<DIFF>(bridge, v_cur);
                    let m = _mm512_cmpeq_epi8_mask(v_cur, k_lo) & _mm512_cmpeq_epi8_mask(v_hi, k_hi);
                    if m != 0
                        && let Some(hit) = pf.confirm_mask(hay, at, m)
                    {
                        return Some(hit);
                    }
                    v_cur = v_nxt;
                    at += 64;
                }
                while at + 64 <= limit {
                    let m_lo = _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(ptr.add(at) as _), k_lo);
                    if m_lo != 0 {
                        let m = _mm512_mask_cmpeq_epi8_mask(m_lo, _mm512_loadu_si512(ptr.add(at + DIFF as usize) as _), k_hi);
                        if let Some(hit) = pf.confirm_mask(hay, at, m) { return Some(hit); }
                    }
                    at += 64;
                }
            }
            if at < limit {
                let last = limit - 64;
                let m_lo = _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(ptr.add(last) as _), k_lo);
                if m_lo != 0 {
                    let m = _mm512_mask_cmpeq_epi8_mask(m_lo, _mm512_loadu_si512(ptr.add(last + DIFF as usize) as _), k_hi);
                    return pf.confirm_mask(hay, last, m);
                }
            }
            None
        }
    }
    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    macro_rules! disp_alignr {
        ($fn_alignr:ident, $pf:expr, $hay:expr) => {{
            let diff = $pf.idx0.abs_diff($pf.idx1);
            if (1..=15).contains(&diff) {
                let (lo_off, b_lo, b_hi) = if $pf.idx0 < $pf.idx1 {
                    ($pf.idx0, $pf.b0, $pf.b1)
                } else {
                    ($pf.idx1, $pf.b1, $pf.b0)
                };
                match diff {
                    1 => return $fn_alignr::<1>($pf, $hay, lo_off, b_lo, b_hi),
                    2 => return $fn_alignr::<2>($pf, $hay, lo_off, b_lo, b_hi),
                    3 => return $fn_alignr::<3>($pf, $hay, lo_off, b_lo, b_hi),
                    4 => return $fn_alignr::<4>($pf, $hay, lo_off, b_lo, b_hi),
                    5 => return $fn_alignr::<5>($pf, $hay, lo_off, b_lo, b_hi),
                    6 => return $fn_alignr::<6>($pf, $hay, lo_off, b_lo, b_hi),
                    7 => return $fn_alignr::<7>($pf, $hay, lo_off, b_lo, b_hi),
                    8 => return $fn_alignr::<8>($pf, $hay, lo_off, b_lo, b_hi),
                    9 => return $fn_alignr::<9>($pf, $hay, lo_off, b_lo, b_hi),
                    10 => return $fn_alignr::<10>($pf, $hay, lo_off, b_lo, b_hi),
                    11 => return $fn_alignr::<11>($pf, $hay, lo_off, b_lo, b_hi),
                    12 => return $fn_alignr::<12>($pf, $hay, lo_off, b_lo, b_hi),
                    13 => return $fn_alignr::<13>($pf, $hay, lo_off, b_lo, b_hi),
                    14 => return $fn_alignr::<14>($pf, $hay, lo_off, b_lo, b_hi),
                    15 => return $fn_alignr::<15>($pf, $hay, lo_off, b_lo, b_hi),
                    _ => {}
                }
            }
        }};
    }
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw")]
    pub(super) unsafe fn find_avx512(pf: &NibblePrefilter, hay: &[u8]) -> Option<usize> {
        unsafe {
            disp_alignr!(find_avx512_alignr, pf, hay);
            let (limit, mut at, ptr) = (hay.len() - pf.idx0.max(pf.idx1), 0usize, hay.as_ptr());
            let (k0, k1, p0, p1) = (_mm512_set1_epi8(pf.b0 as i8), _mm512_set1_epi8(pf.b1 as i8), ptr.add(pf.idx0), ptr.add(pf.idx1));
            let h = |o: usize| -> u64 {
                let m0 = _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(p0.add(o) as _), k0);
                if m0 == 0 { 0 } else { _mm512_mask_cmpeq_epi8_mask(m0, _mm512_loadu_si512(p1.add(o) as _), k1) }
            };
            while at + 256 <= limit {
                let (m0, m1, m2, m3) = (h(at), h(at + 64), h(at + 128), h(at + 192));
                if (m0 | m1 | m2 | m3) != 0 {
                    for (o, m) in [(0, m0), (64, m1), (128, m2), (192, m3)] {
                        if let Some(hit) = pf.confirm_mask(hay, at + o, m) { return Some(hit); }
                    }
                }
                at += 256;
            }
            while at + 64 <= limit {
                if let Some(hit) = pf.confirm_mask(hay, at, h(at)) { return Some(hit); }
                at += 64;
            }
            if at < limit { return pf.confirm_mask(hay, limit - 64, h(limit - 64)); }
            None
        }
    }
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    unsafe fn find_avx2_alignr<const DIFF: i32>(pf: &NibblePrefilter, hay: &[u8], lo_off: usize, b_lo: u8, b_hi: u8) -> Option<usize> {
        unsafe {
            let (limit, mut at, ptr) = (hay.len() - pf.idx0.max(pf.idx1), 0usize, hay.as_ptr().add(lo_off));
            let (k_lo, k_hi) = (_mm256_set1_epi8(b_lo as i8), _mm256_set1_epi8(b_hi as i8));
            if at + 32 <= limit {
                let mut v_cur = _mm256_loadu_si256(ptr as _);
                while at + 64 <= limit {
                    let v_nxt = _mm256_loadu_si256(ptr.add(at + 32) as _);
                    let bridge = _mm256_permute2x128_si256::<0x21>(v_cur, v_nxt);
                    let v_hi = _mm256_alignr_epi8::<DIFF>(bridge, v_cur);
                    let c = _mm256_and_si256(_mm256_cmpeq_epi8(v_cur, k_lo), _mm256_cmpeq_epi8(v_hi, k_hi));
                    if _mm256_testz_si256(c, c) == 0 {
                        let m = _mm256_movemask_epi8(c) as u32 as u64;
                        if let Some(hit) = pf.confirm_mask(hay, at, m) { return Some(hit); }
                    }
                    v_cur = v_nxt;
                    at += 32;
                }
                while at + 32 <= limit {
                    let c = _mm256_and_si256(
                        _mm256_cmpeq_epi8(_mm256_loadu_si256(ptr.add(at) as _), k_lo),
                        _mm256_cmpeq_epi8(_mm256_loadu_si256(ptr.add(at + DIFF as usize) as _), k_hi),
                    );
                    if _mm256_testz_si256(c, c) == 0 {
                        let m = _mm256_movemask_epi8(c) as u32 as u64;
                        if let Some(hit) = pf.confirm_mask(hay, at, m) { return Some(hit); }
                    }
                    at += 32;
                }
            }
            if at < limit {
                let last = limit - 32;
                let c = _mm256_and_si256(
                    _mm256_cmpeq_epi8(_mm256_loadu_si256(ptr.add(last) as _), k_lo),
                    _mm256_cmpeq_epi8(_mm256_loadu_si256(ptr.add(last + DIFF as usize) as _), k_hi),
                );
                let m = _mm256_movemask_epi8(c) as u32 as u64;
                return pf.confirm_mask(hay, last, m);
            }
            None
        }
    }
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn find_avx2(pf: &NibblePrefilter, hay: &[u8]) -> Option<usize> {
        unsafe {
            disp_alignr!(find_avx2_alignr, pf, hay);
            let (limit, mut at, ptr) = (hay.len() - pf.idx0.max(pf.idx1), 0usize, hay.as_ptr());
            let (k0, k1, p0, p1) = (_mm256_set1_epi8(pf.b0 as i8), _mm256_set1_epi8(pf.b1 as i8), ptr.add(pf.idx0), ptr.add(pf.idx1));
            let c32 = |o: usize| {
                _mm256_and_si256(
                    _mm256_cmpeq_epi8(_mm256_loadu_si256(p0.add(o) as _), k0),
                    _mm256_cmpeq_epi8(_mm256_loadu_si256(p1.add(o) as _), k1),
                )
            };
            while at + 128 <= limit {
                let (c0, c1, c2, c3) = (c32(at), c32(at + 32), c32(at + 64), c32(at + 96));
                let any = _mm256_or_si256(_mm256_or_si256(c0, c1), _mm256_or_si256(c2, c3));
                if _mm256_testz_si256(any, any) == 0 {
                    for (o, c) in [(0, c0), (32, c1), (64, c2), (96, c3)] {
                        let m = _mm256_movemask_epi8(c) as u32 as u64;
                        if let Some(hit) = pf.confirm_mask(hay, at + o, m) { return Some(hit); }
                    }
                }
                at += 128;
            }
            while at + 32 <= limit {
                let m = _mm256_movemask_epi8(c32(at)) as u32 as u64;
                if let Some(hit) = pf.confirm_mask(hay, at, m) { return Some(hit); }
                at += 32;
            }
            if at < limit {
                let m = _mm256_movemask_epi8(c32(limit - 32)) as u32 as u64;
                return pf.confirm_mask(hay, limit - 32, m);
            }
            None
        }
    }
    def_find_4x_x86!(find_sse2, "sse2", 16, _mm_set1_epi8, _mm_loadu_si128, _mm_cmpeq_epi8, |v| _mm_movemask_epi8(v) as u32);
    macro_rules! def_ascii_x86 {
        ($($(#[$m:meta])? $name:ident($feat:literal, $w:expr, $ty:ty, $z:expr, $ld:ident, $or:ident, $mv:ident)),* $(,)?) => {$(
            $(#[$m])? #[target_feature(enable = $feat)]
            pub(super) unsafe fn $name(bytes: &[u8]) -> bool { def_is_ascii!(bytes, $w, $ty, $z, $ld, $or, |v| $mv(v) != 0) }
        )*};
    }
    def_ascii_x86!(
        #[cfg(target_arch = "x86_64")]
        is_ascii_avx512("avx512f,avx512bw", 64, __m512i, _mm512_setzero_si512(), _mm512_loadu_si512, _mm512_or_si512, _mm512_movepi8_mask),
        is_ascii_avx2("avx2", 32, __m256i, _mm256_setzero_si256(), _mm256_loadu_si256, _mm256_or_si256, _mm256_movemask_epi8),
        is_ascii_sse2("sse2", 16, __m128i, _mm_setzero_si128(), _mm_loadu_si128, _mm_or_si128, _mm_movemask_epi8),
    );
}
}
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod neon_p {
    use super::*;
    use core::arch::aarch64::*;
    pub(super) fn memchr_byte(hay: &[u8], needle: u8) -> Option<usize> {
        unsafe {
            let (nl, mut at) = (vdupq_n_u8(needle), 0usize);
            while at + 16 <= hay.len() {
                let eq = vceqq_u8(vld1q_u8(hay.as_ptr().add(at)), nl);
                if vmaxvq_u8(eq) != 0 {
                    let nib = vshrn_n_u16::<4>(vreinterpretq_u16_u8(eq));
                    return Some(
                        at + (vget_lane_u64::<0>(vreinterpret_u64_u8(nib)).trailing_zeros() >> 2)
                            as usize,
                    );
                }
                at += 16;
            }
            hay[at..].iter().position(|&b| b == needle).map(|p| at + p)
        }
    }
    pub(super) fn memrchr_nl(hay: &[u8]) -> Option<usize> {
        unsafe {
            let (nl, ptr, mut i) = (vdupq_n_u8(b'\n'), hay.as_ptr(), hay.len());
            while i >= 64 {
                let x = vld4q_u8(ptr.add(i - 64));
                let (e0, e1, e2, e3) = (
                    vceqq_u8(x.0, nl),
                    vceqq_u8(x.1, nl),
                    vceqq_u8(x.2, nl),
                    vceqq_u8(x.3, nl),
                );
                let any = vorrq_u8(vorrq_u8(e0, e1), vorrq_u8(e2, e3));
                if vmaxvq_u8(any) != 0 {
                    let m = crate::json_scan::neon_movemask_bulk(e0, e1, e2, e3);
                    return Some(i - 1 - m.leading_zeros() as usize);
                }
                i -= 64;
            }
            while i >= 16 {
                let eq = vceqq_u8(vld1q_u8(ptr.add(i - 16)), nl);
                if vmaxvq_u8(eq) != 0 {
                    let nib = vget_lane_u64::<0>(vreinterpret_u64_u8(vshrn_n_u16::<4>(
                        vreinterpretq_u16_u8(eq),
                    )));
                    return Some(i - 1 - (nib.leading_zeros() >> 2) as usize);
                }
                i -= 16;
            }
            memrchr_nl_swar(&hay[..i])
        }
    }
    pub(super) fn find(pf: &NibblePrefilter, hay: &[u8]) -> Option<usize> {
        unsafe {
            let (limit, mut at, ptr) = (hay.len() - pf.idx0.max(pf.idx1), 0usize, hay.as_ptr());
            let (k0, k1) = (vdupq_n_u8(pf.b0), vdupq_n_u8(pf.b1));
            let chk = |base: usize| {
                let eq = vandq_u8(
                    vceqq_u8(vld1q_u8(ptr.add(base + pf.idx0)), k0),
                    vceqq_u8(vld1q_u8(ptr.add(base + pf.idx1)), k1),
                );
                if vmaxvq_u8(eq) != 0 {
                    let mut m = vget_lane_u64::<0>(vreinterpret_u64_u8(vshrn_n_u16::<4>(
                        vreinterpretq_u16_u8(eq),
                    )));
                    while m != 0 {
                        let lane = (m.trailing_zeros() >> 2) as usize;
                        if pf.confirm_at(hay, base + lane) {
                            return Some(base + lane);
                        }
                        m &= !(0xFu64 << (lane * 4));
                    }
                }
                None
            };
            while at + 16 <= limit {
                if let Some(h) = chk(at) {
                    return Some(h);
                }
                at += 16;
            }
            (at < limit).then(|| chk(limit - 16)).flatten()
        }
    }
    pub(super) fn is_ascii(bytes: &[u8]) -> bool {
        def_is_ascii!(
            bytes,
            16,
            uint8x16_t,
            vdupq_n_u8(0),
            vld1q_u8,
            vorrq_u8,
            |v| vmaxvq_u8(v) >= 0x80
        )
    }
}
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm_p {
    use super::*;
    use core::arch::wasm32::*;
    pub(super) fn memchr_byte(hay: &[u8], needle: u8) -> Option<usize> {
        let (nl, mut at) = (u8x16_splat(needle), 0usize);
        while at + 16 <= hay.len() {
            let m = u8x16_bitmask(u8x16_eq(
                unsafe { v128_load(hay.as_ptr().add(at) as _) },
                nl,
            ));
            if m != 0 {
                return Some(at + m.trailing_zeros() as usize);
            }
            at += 16;
        }
        hay[at..].iter().position(|&b| b == needle).map(|p| at + p)
    }
    pub(super) fn find(pf: &NibblePrefilter, hay: &[u8]) -> Option<usize> {
        def_find_simd!(
            pf,
            hay,
            16,
            u8x16_splat,
            v128_load,
            u8x16_eq,
            v128_and,
            u8x16_bitmask
        )
    }
    pub(super) fn is_ascii(bytes: &[u8]) -> bool {
        def_is_ascii!(
            bytes,
            16,
            v128,
            u8x16_splat(0),
            v128_load,
            v128_or,
            |v| u8x16_bitmask(v) != 0
        )
    }
}
/// Diodic SIMD rare-pair literal prefilter with register-width `u64` confirmation.
#[derive(Clone, Debug)]
pub struct NibblePrefilter {
    needle: Vec<u8>,
    idx0: usize,
    b0: u8,
    idx1: usize,
    b1: u8,
    confirm_key: u64,
    confirm_mask: u64,
}
impl NibblePrefilter {
    /// Build a prefilter for `needle`, or `None` if `needle` is empty.
    pub fn new(needle: &[u8]) -> Option<Self> {
        if needle.is_empty() {
            return None;
        }
        // Exact all-pairs joint cycle-cost selection: gives 1 <= |j - i| <= 15 the single-load
        // vpalignr discount while penalizing identical bytes, adjacent bigrams, and distant offsets.
        let (idx0, idx1) = if needle.len() == 1 {
            (0, 0)
        } else {
            let n = needle.len();
            let target_span = (n - 1).min(15);
            let mut best_cost = u64::MAX;
            let mut best_pair = (0usize, 1usize);
            for i in 0..n {
                let ri = u64::from(JSON_PREFILTER_RANK[needle[i] as usize]);
                for j in (i + 1)..n {
                    let rj = u64::from(JSON_PREFILTER_RANK[needle[j] as usize]);
                    let dist = j - i;
                    // Reward wide span across key+value (up to 15 bytes inside vpalignr window)
                    // so `"key":"value"` needles never collapse both bytes into the common key prefix.
                    let mut cost = (ri + rj) * 8 + (target_span.saturating_sub(dist) as u64) * 24;
                    if dist > 15 {
                        // Outside single-load vpalignr window: doubles unaligned vector loads.
                        cost += 220;
                    }
                    if needle[i] == needle[j] {
                        cost += 400;
                    } else if dist == 1 {
                        // Adjacent bigrams correlate strongly in JSON syntax.
                        cost += 60;
                    }
                    if j > 32 {
                        cost += ((j - 32) as u64) * 6;
                    }
                    if cost < best_cost {
                        best_cost = cost;
                        best_pair = (i, j);
                    }
                }
            }
            best_pair
        };
        let clen = needle.len().min(8);
        let confirm_mask = if clen == 8 {
            u64::MAX
        } else {
            (1u64 << (8 * clen)) - 1
        };
        let mut buf = [0u8; 8];
        buf[..clen].copy_from_slice(&needle[..clen]);
        Some(Self {
            needle: needle.to_vec(),
            idx0,
            b0: needle[idx0],
            idx1,
            b1: needle[idx1],
            confirm_key: u64::from_le_bytes(buf) & confirm_mask,
            confirm_mask,
        })
    }
    #[allow(dead_code)]
    #[inline(always)]
    pub(crate) fn needle(&self) -> &[u8] {
        &self.needle
    }
    #[inline]
    pub fn matches(&self, hay: &[u8]) -> bool {
        self.find_first(hay).is_some()
    }
    #[inline]
    pub fn find_first(&self, hay: &[u8]) -> Option<usize> {
        if hay.len() < self.needle.len() {
            return None;
        }
        if self.needle.len() == 1 {
            return memchr_byte(hay, self.b0);
        }
        let max_off = self.idx0.max(self.idx1);
        crate::dispatch_arch!(
            avx512(hay.len() >= 64 + max_off) => unsafe { x86::find_avx512(self, hay) },
            avx2(hay.len() >= 32 + max_off) => unsafe { x86::find_avx2(self, hay) },
            sse(hay.len() >= 16 + max_off) => unsafe { x86::find_sse2(self, hay) },
            neon(hay.len() >= 16 + max_off) => neon_p::find(self, hay),
            wasm(hay.len() >= 16 + max_off) => wasm_p::find(self, hay),
            scalar => { let _ = max_off; self.find_scalar(hay, 0) },
        )
    }
    #[inline(always)]
    fn confirm_at(&self, hay: &[u8], at: usize) -> bool {
        let n = self.needle.len();
        if at + n > hay.len() {
            return false;
        }
        if n <= 8 {
            return if at + 8 <= hay.len() {
                let w =
                    u64::from_le(unsafe { (hay.as_ptr().add(at) as *const u64).read_unaligned() });
                (w & self.confirm_mask) == self.confirm_key
            } else {
                let p = unsafe { hay.as_ptr().add(at) };
                let np = self.needle.as_ptr();
                for k in 0..n {
                    if unsafe { *p.add(k) != *np.add(k) } {
                        return false;
                    }
                }
                true
            };
        }
        if n <= 16 && at + 16 <= hay.len() {
            let p = unsafe { hay.as_ptr().add(at) };
            let np = self.needle.as_ptr();
            let head = u64::from_le(unsafe { (p as *const u64).read_unaligned() });
            let tail = u64::from_le(unsafe { (p.add(n - 8) as *const u64).read_unaligned() });
            let ntail = u64::from_le(unsafe { (np.add(n - 8) as *const u64).read_unaligned() });
            return head == self.confirm_key && tail == ntail;
        }
        if n <= 32 && at + 32 <= hay.len() {
            let p = unsafe { hay.as_ptr().add(at) };
            let np = self.needle.as_ptr();
            let (h0, t0) = unsafe {
                (
                    (p as *const u128).read_unaligned(),
                    (p.add(n - 16) as *const u128).read_unaligned(),
                )
            };
            let (nh0, nt0) = unsafe {
                (
                    (np as *const u128).read_unaligned(),
                    (np.add(n - 16) as *const u128).read_unaligned(),
                )
            };
            return h0 == nh0 && t0 == nt0;
        }
        let p = unsafe { hay.as_ptr().add(at) };
        let np = self.needle.as_ptr();
        let mut off = 0usize;
        while off + 8 <= n {
            let a = unsafe { (p.add(off) as *const u64).read_unaligned() };
            let b = unsafe { (np.add(off) as *const u64).read_unaligned() };
            if a != b {
                return false;
            }
            off += 8;
        }
        unsafe {
            (p.add(n - 8) as *const u64).read_unaligned()
                == (np.add(n - 8) as *const u64).read_unaligned()
        }
    }
    #[allow(dead_code)]
    #[inline(always)]
    fn confirm_mask(&self, hay: &[u8], base: usize, mut m: u64) -> Option<usize> {
        while m != 0 {
            let pos = base + m.trailing_zeros() as usize;
            if self.confirm_at(hay, pos) {
                return Some(pos);
            }
            m &= m.wrapping_sub(1);
        }
        None
    }
    #[inline]
    fn find_scalar(&self, hay: &[u8], mut i: usize) -> Option<usize> {
        let end = hay.len().checked_sub(self.needle.len()).map(|v| v + 1)?;
        while i < end {
            if hay[i + self.idx0] == self.b0
                && hay[i + self.idx1] == self.b1
                && self.confirm_at(hay, i)
            {
                return Some(i);
            }
            i += 1;
        }
        None
    }
}
#[inline]
pub fn is_pure_ascii_simd(bytes: &[u8]) -> bool {
    crate::dispatch_arch!(
        avx512(bytes.len() >= 64) => unsafe { x86::is_ascii_avx512(bytes) },
        avx2(bytes.len() >= 32) => unsafe { x86::is_ascii_avx2(bytes) },
        sse(bytes.len() >= 16) => unsafe { x86::is_ascii_sse2(bytes) },
        neon(bytes.len() >= 16) => neon_p::is_ascii(bytes),
        wasm(bytes.len() >= 16) => wasm_p::is_ascii(bytes),
        scalar => is_ascii_scalar(bytes),
    )
}
#[inline]
fn is_ascii_scalar(bytes: &[u8]) -> bool {
    let (chunks, rest) = bytes.as_chunks::<8>();
    (chunks.iter().fold(0u64, |a, &c| a | u64::from_ne_bytes(c)) & 0x8080_8080_8080_8080) == 0
        && rest.iter().all(|&b| b < 0x80)
}
