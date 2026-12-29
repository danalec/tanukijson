// SPDX-License-Identifier: AGPL-3.0-only

//! High-speed raw-to-raw JSON whitespace minifier (`#![no_std] + alloc` and `std`).
//!
//! Runtime-dispatched across `AVX-512` (`VPCLMULQDQ`/`VBMI2`/`BW`), `AVX2`, `SSE4.2`,
//! ARM64 `NEON`+`PMULL`, WebAssembly `simd128`, and portable scalar kernels, plus
//! multi-core `minify_par` and zero-allocation `minify_in_place`.
//! Strips ASCII whitespace outside strings while keeping string contents (and UTF-8
//! sequences) verbatim, and rejects unterminated string literals at EOF.
//!
//! ```rust
//! use tanukijson::{minify, minify_into, JsonParseError};
//!
//! let input = "{\n  \"k\": \"v with spaces\",\n  \"n\": [1, 2]\n}";
//! assert_eq!(minify(input)?, r#"{"k":"v with spaces","n":[1,2]}"#);
//!
//! let mut buf = Vec::new();
//! minify_into(input, &mut buf)?;
//! assert_eq!(buf, br#"{"k":"v with spaces","n":[1,2]}"#);
//! # Ok::<(), JsonParseError>(())
//! ```
crate::x86_sse2! { use crate::detect; }
use crate::json_scan::{self, Carry};
use crate::parser::JsonParseError;
use alloc::{string::String, vec::Vec};
/// Minify `input` into a new compact `String`, removing whitespace outside strings.
pub fn minify(input: &str) -> Result<String, JsonParseError> {
    let mut out = Vec::new();
    minify_into(input, &mut out)?;
    Ok(unsafe { String::from_utf8_unchecked(out) })
}
/// Minify `input` into `out` (cleared first), reusing its capacity.
pub fn minify_into(input: &str, out: &mut Vec<u8>) -> Result<(), JsonParseError> {
    minify_bytes_into(input.as_bytes(), out)
}
/// Minify raw JSON `bytes` into `out` (cleared first) with fused single-pass SIMD UTF-8 validation.
pub fn minify_bytes_checked_into(bytes: &[u8], out: &mut Vec<u8>) -> Result<(), JsonParseError> {
    out.clear();
    if bytes.is_empty() {
        return Ok(());
    }
    minify_raw_with_seed::<true>(bytes, out, Carry::default(), true)
}
/// Minify raw JSON `bytes` into a compact `String` with fused single-pass SIMD UTF-8 validation.
pub fn minify_bytes_checked(bytes: &[u8]) -> Result<String, JsonParseError> {
    let mut out = Vec::new();
    minify_bytes_checked_into(bytes, &mut out)?;
    Ok(unsafe { String::from_utf8_unchecked(out) })
}
/// Minify raw UTF-8 JSON bytes into `out` (cleared first), reusing its capacity.
pub fn minify_bytes_into(bytes: &[u8], out: &mut Vec<u8>) -> Result<(), JsonParseError> {
    out.clear();
    if bytes.is_empty() {
        return Ok(());
    }
    minify_raw_with_seed::<false>(bytes, out, Carry::default(), true)
}
#[inline]
fn minify_raw_dispatch<const CHECK_UTF8: bool>(
    src: *const u8,
    len: usize,
    dst: *mut u8,
    seed: Carry,
    allow_tail_overrun: bool,
    check_eof: bool,
) -> Result<usize, JsonParseError> {
    let _ = allow_tail_overrun;
    crate::dispatch_arch! {
        avx512(detect::avx512bw() && detect::pclmulqdq() && detect::avx2() && detect::bmi2_popcnt()) => unsafe {
            minify_avx512_raw::<CHECK_UTF8>(src, len, dst, seed, allow_tail_overrun, check_eof)
        },
        avx2(json_scan::has_avx2_pclmulqdq() && detect::bmi2_popcnt()) => unsafe {
            minify_avx2_raw::<CHECK_UTF8>(src, len, dst, seed, check_eof)
        },
        sse(json_scan::has_sse42()) => unsafe {
            if CHECK_UTF8 {
                crate::utf8::validate_utf8_str(core::slice::from_raw_parts(src, len))?;
            }
            minify_sse42_raw(src, len, dst, seed, check_eof)
        },
        neon(true) => unsafe { minify_neon_raw::<CHECK_UTF8>(src, len, dst, seed, check_eof) },
        wasm(true) => unsafe { minify_wasm_raw::<CHECK_UTF8>(src, len, dst, seed, check_eof) },
        scalar => unsafe {
            if CHECK_UTF8 {
                crate::utf8::validate_utf8_str(core::slice::from_raw_parts(src, len))?;
            }
            minify_scalar_raw(src, len, dst, seed, check_eof)
        },
    }
}
#[inline]
fn minify_raw_with_seed<const CHECK_UTF8: bool>(
    bytes: &[u8],
    out: &mut Vec<u8>,
    seed: Carry,
    check_eof: bool,
) -> Result<(), JsonParseError> {
    out.clear();
    out.reserve(bytes.len() + 128);
    let written = minify_raw_dispatch::<CHECK_UTF8>(
        bytes.as_ptr(),
        bytes.len(),
        out.as_mut_ptr(),
        seed,
        true,
        check_eof,
    )?;
    unsafe { out.set_len(written) };
    Ok(())
}
/// Minify JSON bytes in-place inside `buf`, returning the minified byte length.
pub fn minify_in_place(buf: &mut [u8]) -> Result<usize, JsonParseError> {
    if buf.is_empty() {
        return Ok(0);
    }
    let ptr = buf.as_mut_ptr();
    minify_raw_dispatch::<false>(ptr, buf.len(), ptr, Carry::default(), false, true)
}
/// Minify raw JSON `buf` in-place with fused single-pass SIMD UTF-8 validation,
/// returning the minified byte length.
pub fn minify_bytes_checked_in_place(buf: &mut [u8]) -> Result<usize, JsonParseError> {
    if buf.is_empty() {
        return Ok(0);
    }
    let ptr = buf.as_mut_ptr();
    minify_raw_dispatch::<true>(ptr, buf.len(), ptr, Carry::default(), false, true)
}
#[inline]
fn chunk_string_parity(bytes: &[u8], init_esc: bool) -> bool {
    let mut parity = false;
    #[allow(unused_mut)]
    let (mut pe, mut at) = (u64::from(init_esc), 0usize);
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if detect::avx512bw() && detect::bmi2_popcnt() && bytes.len() >= 128 {
        #[target_feature(enable = "avx512f,avx512bw,bmi1,bmi2,lzcnt,popcnt")]
        unsafe fn avx512_parity(bytes: &[u8], parity: &mut bool, pe: &mut u64, at: &mut usize) {
            use crate::x86_arch::*;
            let (qv, bsv) = (_mm512_set1_epi8(b'"' as i8), _mm512_set1_epi8(b'\\' as i8));
            while *at + 128 <= bytes.len() {
                let p = unsafe { bytes.as_ptr().add(*at) };
                let (v0, v1) = unsafe {
                    (
                        _mm512_loadu_si512(p as _),
                        _mm512_loadu_si512(p.add(64) as _),
                    )
                };
                let (q0, q1) = (
                    _mm512_cmpeq_epi8_mask(v0, qv),
                    _mm512_cmpeq_epi8_mask(v1, qv),
                );
                let (b0, b1) = (
                    _mm512_cmpeq_epi8_mask(v0, bsv),
                    _mm512_cmpeq_epi8_mask(v1, bsv),
                );
                let (e0, e1) = json_scan::esc_parity_pair(b0, b1, pe);
                *parity ^= (((q0 & !e0) ^ (q1 & !e1)).count_ones() & 1) != 0;
                *at += 128;
            }
        }
        unsafe { avx512_parity(bytes, &mut parity, &mut pe, &mut at) };
    }
    #[cfg(all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ))]
    if detect::avx2() && detect::bmi2_popcnt() && at + 64 <= bytes.len() {
        #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
        unsafe fn avx2_parity(bytes: &[u8], parity: &mut bool, pe: &mut u64, at: &mut usize) {
            use crate::x86_arch::*;
            let (qv, bsv) = (_mm256_set1_epi8(b'"' as i8), _mm256_set1_epi8(b'\\' as i8));
            while *at + 64 <= bytes.len() {
                let p = unsafe { bytes.as_ptr().add(*at) };
                let (v0, v1) = unsafe {
                    (
                        _mm256_loadu_si256(p as _),
                        _mm256_loadu_si256(p.add(32) as _),
                    )
                };
                let q = u64::from(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v0, qv)) as u32)
                    | (u64::from(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v1, qv)) as u32) << 32);
                let bs = u64::from(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v0, bsv)) as u32)
                    | (u64::from(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v1, bsv)) as u32) << 32);
                let esc = json_scan::esc_parity_step(bs, pe);
                *parity ^= ((q & !esc).count_ones() & 1) != 0;
                *at += 64;
            }
        }
        unsafe { avx2_parity(bytes, &mut parity, &mut pe, &mut at) };
    }
    let mut esc = pe != 0;
    for &b in &bytes[at..] {
        if b == b'"' && !esc {
            parity = !parity;
        }
        esc = b == b'\\' && !esc;
    }
    parity
}
fn minify_par_core<const CHECK_UTF8: bool>(
    bytes: &[u8],
    out: &mut Vec<u8>,
) -> Result<(), JsonParseError> {
    const PAR_MIN_BYTES: usize = 262_144;
    let n_threads = crate::pool::effective_threads();
    if bytes.len() < PAR_MIN_BYTES || n_threads <= 1 {
        return if CHECK_UTF8 {
            minify_bytes_checked_into(bytes, out)
        } else {
            minify_bytes_into(bytes, out)
        };
    }
    let mut ranges = json_scan::par_4096_ranges(bytes.len(), n_threads);
    if CHECK_UTF8 {
        // Align interior chunk boundaries to UTF-8 codepoint boundaries (at most +3 continuation bytes)
        // so each worker validates UTF-8 independently in its fused pass.
        for i in 1..ranges.len() {
            let mut bnd = ranges[i].0;
            let lim = (bnd + 3).min(bytes.len());
            while bnd < lim && (bytes[bnd] & 0xC0) == 0x80 {
                bnd += 1;
            }
            ranges[i - 1].1 = bnd;
            ranges[i].0 = bnd;
        }
        ranges.retain(|&(s, e)| s < e);
    }
    let pool = crate::pool::global_pool();
    let esc_starts: Vec<bool> = ranges
        .iter()
        .map(|&(s, _)| json_scan::trailing_bs_parity(bytes, s))
        .collect();
    let parities = pool.par_map_indexed(ranges.len(), 2, &|idx, _: &mut ()| {
        let (s, e) = ranges[idx];
        chunk_string_parity(&bytes[s..e], esc_starts[idx])
    });
    let mut in_str_starts = Vec::with_capacity(ranges.len());
    let mut running = false;
    for p in parities {
        in_str_starts.push(running);
        running ^= p;
    }
    if running {
        if CHECK_UTF8 {
            crate::utf8::validate_utf8_str(bytes)?;
        }
        return Err(crate::index_parser::error_at_static(
            bytes,
            bytes.len(),
            "Unterminated string",
        ));
    }
    let parts: Vec<Result<Vec<u8>, JsonParseError>> =
        pool.par_map_indexed(ranges.len(), 2, &|idx, _: &mut ()| {
            let (s, e) = ranges[idx];
            let mut part = Vec::new();
            let seed = Carry {
                in_string: in_str_starts[idx],
                run: esc_starts[idx],
                parity: esc_starts[idx],
            };
            minify_raw_with_seed::<CHECK_UTF8>(&bytes[s..e], &mut part, seed, false)?;
            Ok(part)
        });
    let mut total = 0usize;
    for p in &parts {
        match p {
            Ok(v) => total += v.len(),
            Err(_) => {
                // Re-locate exact global byte offset of UTF-8 error across `bytes`.
                if CHECK_UTF8 {
                    crate::utf8::validate_utf8_str(bytes)?;
                }
                return Err(p.as_ref().err().unwrap().clone());
            }
        }
    }
    out.clear();
    out.reserve(total);
    for p in parts.into_iter().flatten() {
        crate::bpath_prim::fast_extend_bytes(out, &p);
    }
    Ok(())
}
/// Parallel JSON whitespace minifier writing into `out` using [`crate::pool::global_pool`] for inputs `>= 256 KiB`.
pub fn minify_par_into(input: &str, out: &mut Vec<u8>) -> Result<(), JsonParseError> {
    minify_par_core::<false>(input.as_bytes(), out)
}
/// Parallel JSON whitespace minifier using [`crate::pool::global_pool`] for inputs `>= 256 KiB`.
pub fn minify_par(input: &str) -> Result<String, JsonParseError> {
    let mut out = Vec::new();
    minify_par_into(input, &mut out)?;
    Ok(unsafe { String::from_utf8_unchecked(out) })
}
/// Parallel raw-byte JSON whitespace minifier with fused SIMD UTF-8 validation writing into `out`.
pub fn minify_par_bytes_checked_into(
    bytes: &[u8],
    out: &mut Vec<u8>,
) -> Result<(), JsonParseError> {
    minify_par_core::<true>(bytes, out)
}
/// Parallel raw-byte JSON whitespace minifier with fused SIMD UTF-8 validation.
pub fn minify_par_bytes_checked(bytes: &[u8]) -> Result<String, JsonParseError> {
    let mut out = Vec::new();
    minify_par_bytes_checked_into(bytes, &mut out)?;
    Ok(unsafe { String::from_utf8_unchecked(out) })
}
#[cold]
#[inline(never)]
unsafe fn cold_unterminated_err(
    src: *const u8,
    len: usize,
    dst_base: *mut u8,
    dst: *mut u8,
) -> JsonParseError {
    let (ptr, n) = if core::ptr::eq(src, dst_base as *const u8) {
        (dst_base as *const u8, (dst as usize) - (dst_base as usize))
    } else {
        (src, len)
    };
    let slice = unsafe { core::slice::from_raw_parts(ptr, n) };
    crate::index_parser::error_at_static(slice, n, "Unterminated string")
}
#[allow(dead_code)]
#[cold]
#[inline(never)]
unsafe fn cold_utf8_err(
    src: *const u8,
    len: usize,
    at: usize,
    dst_base: *mut u8,
    dst: *mut u8,
) -> JsonParseError {
    if !core::ptr::eq(src, dst_base as *const u8) {
        return crate::utf8::cold_utf8_error(unsafe { core::slice::from_raw_parts(src, len) });
    }
    let written = (dst as usize) - (dst_base as usize);
    let head = unsafe { core::slice::from_raw_parts(dst_base as *const u8, written) };
    if core::str::from_utf8(head).is_err() {
        return crate::utf8::cold_utf8_error(head);
    }
    let tail = unsafe { core::slice::from_raw_parts(src.add(at.min(len)), len.saturating_sub(at)) };
    crate::utf8::cold_utf8_error(tail)
}
#[inline]
unsafe fn finish_minify_tail(
    src: *const u8,
    len: usize,
    at: usize,
    carry: Carry,
    dst_base: *mut u8,
    mut dst: *mut u8,
    check_eof: bool,
) -> Result<usize, JsonParseError> {
    let (mut esc, mut in_str) = (carry.run && carry.parity, carry.in_string);
    let mut i = at;
    while i < len {
        let b = unsafe { *src.add(i) };
        let boundary = b == b'"' && !esc;
        esc = b == b'\\' && !esc;
        if in_str || !json_scan::is_whitespace(b) {
            unsafe {
                *dst = b;
                dst = dst.add(1);
            }
        }
        in_str ^= boundary;
        i += 1;
    }
    if check_eof && in_str {
        return Err(unsafe { cold_unterminated_err(src, len, dst_base, dst) });
    }
    Ok((dst as usize) - (dst_base as usize))
}
#[inline]
unsafe fn minify_scalar_raw(
    src: *const u8,
    len: usize,
    dst: *mut u8,
    seed: Carry,
    check_eof: bool,
) -> Result<usize, JsonParseError> {
    unsafe { finish_minify_tail(src, len, 0, seed, dst, dst, check_eof) }
}
#[cfg(test)]
pub(crate) fn minify_scalar_into(bytes: &[u8], out: &mut Vec<u8>) -> Result<(), JsonParseError> {
    out.clear();
    if bytes.is_empty() {
        return Ok(());
    }
    out.reserve(bytes.len());
    let dst = out.as_mut_ptr();
    let n = unsafe { minify_scalar_raw(bytes.as_ptr(), bytes.len(), dst, Carry::default(), true) }?;
    unsafe { out.set_len(n) };
    Ok(())
}
#[cfg(any(
    all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ),
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
mod simd_min {
    use super::*;
    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    use crate::json_scan::esc_parity_step;
    use crate::json_scan::{compact_string_masks, prefix_xor};
    static POPCNT8: [u8; 256] = {
        let (mut t, mut i) = ([0u8; 256], 0usize);
        while i < 256 {
            t[i] = (i as u8).count_ones() as u8;
            i += 1;
        }
        t
    };
    static SHUFFLE_LUT_8: [[u8; 8]; 256] = {
        let (mut lut, mut m) = ([[0x80u8; 8]; 256], 0usize);
        while m < 256 {
            let (mut o, mut b) = (0usize, 0usize);
            while b < 8 {
                if (m & (1 << b)) != 0 {
                    lut[m][o] = b as u8;
                    o += 1;
                }
                b += 1;
            }
            m += 1;
        }
        lut
    };
    #[cfg(any(
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    ))]
    macro_rules! def_compress_tail {
        ($($attr:meta)*; $body:expr) => {
            $(#[$attr])*
            unsafe fn compress_tail_mask_n(src: *const u8, mut dst: *mut u8, mut keep: u64, n_bytes: usize) -> *mut u8 {
                unsafe {
                    let mut off = 0usize;
                    while off < n_bytes {
                        let m = (keep & 0xFF) as usize;
                        $body(src.add(off), dst, SHUFFLE_LUT_8.as_ptr().add(m));
                        dst = dst.add(*POPCNT8.get_unchecked(m) as usize);
                        keep >>= 8;
                        off += 8;
                    }
                    dst
                }
            }
        };
    }
    crate::x86_sse2! {
        #[target_feature(enable = "ssse3")]
        unsafe fn compress_tail_mask_n(src: *const u8, mut dst: *mut u8, mut keep: u64, n_bytes: usize) -> *mut u8 {
            use crate::x86_arch::*;
            unsafe {
                let mut off = 0usize;
                let add8 = _mm_set1_epi8(8);
                while off + 16 <= n_bytes {
                    let v = _mm_loadu_si128(src.add(off) as *const __m128i);
                    let (m0, m1) = ((keep & 0xFF) as usize, ((keep >> 8) & 0xFF) as usize);
                    let s0 = _mm_loadl_epi64(SHUFFLE_LUT_8.as_ptr().add(m0) as *const __m128i);
                    let s1 = _mm_add_epi8(_mm_loadl_epi64(SHUFFLE_LUT_8.as_ptr().add(m1) as *const __m128i), add8);
                    let (c0, c1) = (*POPCNT8.get_unchecked(m0) as usize, *POPCNT8.get_unchecked(m1) as usize);
                    _mm_storel_epi64(dst as *mut __m128i, _mm_shuffle_epi8(v, s0));
                    _mm_storel_epi64(dst.add(c0) as *mut __m128i, _mm_shuffle_epi8(v, s1));
                    dst = dst.add(c0 + c1);
                    keep >>= 16;
                    off += 16;
                }
                while off < n_bytes {
                    let m = (keep & 0xFF) as usize;
                    _mm_storel_epi64(dst as *mut __m128i, _mm_shuffle_epi8(_mm_loadl_epi64(src.add(off) as _), _mm_loadl_epi64(SHUFFLE_LUT_8.as_ptr().add(m) as _)));
                    dst = dst.add(*POPCNT8.get_unchecked(m) as usize);
                    keep >>= 8;
                    off += 8;
                }
                dst
            }
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    def_compress_tail!(inline(always); |s: *const u8, d: *mut u8, lut: *const [u8; 8]| {
        use core::arch::aarch64::*;
        vst1_u8(d, vqtbl1_u8(vcombine_u8(vld1_u8(s), vdup_n_u8(0)), vld1_u8(lut as _)));
    });
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    def_compress_tail!(inline(always); |s: *const u8, d: *mut u8, lut: *const [u8; 8]| {
        use core::arch::wasm32::*;
        v128_store64_lane::<0>(u8x16_swizzle(v128_load64_zero(s as _), v128_load64_zero(lut as _)), d as _);
    });
    #[inline(always)]
    unsafe fn emit_compressed64(p: *const u8, d: *mut u8, drop: u64) -> *mut u8 {
        unsafe {
            if drop == 0 {
                if !core::ptr::eq(p, d) {
                    core::ptr::copy(p, d, 64);
                }
                return d.add(64);
            }
            let cnt = drop.count_ones();
            if cnt == 1 {
                let z = drop.trailing_zeros() as usize;
                if !core::ptr::eq(p, d) {
                    core::ptr::copy(p, d, z);
                }
                core::ptr::copy(p.add(z + 1), d.add(z), 63 - z);
                return d.add(63);
            }
            if cnt == 2 {
                let z0 = drop.trailing_zeros() as usize;
                let z1 = (drop & (drop - 1)).trailing_zeros() as usize;
                if !core::ptr::eq(p, d) {
                    core::ptr::copy(p, d, z0);
                }
                core::ptr::copy(p.add(z0 + 1), d.add(z0), z1 - z0 - 1);
                core::ptr::copy(p.add(z1 + 1), d.add(z1 - 1), 63 - z1);
                return d.add(62);
            }
            if (drop as u32) == 0 {
                if !core::ptr::eq(p, d) {
                    core::ptr::copy(p, d, 32);
                }
                compress_tail_mask_n(p.add(32), d.add(32), !(drop >> 32), 32)
            } else if (drop >> 32) == 0 {
                let d2 = compress_tail_mask_n(p, d, !drop, 32);
                core::ptr::copy(p.add(32), d2, 32);
                d2.add(32)
            } else {
                compress_tail_mask_n(p, d, !drop, 64)
            }
        }
    }
    #[allow(dead_code)]
    #[inline(always)]
    unsafe fn minify_loop64<C: FnMut(*const u8) -> (u64, u64, u64), P: Fn(u64) -> u64 + Copy>(
        src: *const u8,
        len: usize,
        dst_base: *mut u8,
        mut carry: Carry,
        check_eof: bool,
        mut classify: C,
        prefix: P,
    ) -> Result<usize, JsonParseError> {
        let (mut dst, mut at) = (dst_base, 0usize);
        unsafe {
            while at + 64 <= len {
                let p = src.add(at);
                let (ws, q, bs) = classify(p);
                let drop = if q == 0 && !(carry.run && carry.parity) && bs == 0 {
                    if !carry.in_string { ws } else { 0 }
                } else {
                    let (_, in_s, _) = compact_string_masks(q, bs, &mut carry, prefix);
                    ws & !in_s
                };
                dst = emit_compressed64(p, dst, drop);
                at += 64;
            }
            finish_minify_tail(src, len, at, carry, dst_base, dst, check_eof)
        }
    }
    #[allow(unused_macros)]
    macro_rules! run_16x4_loop {
        ($src:expr, $len:expr, $dst:expr, $seed:expr, $check:expr, $prefix:expr, $pack:expr, $eq:expr, $q:expr, $bs:expr, $ws:expr, |$p:ident| $load:expr) => {
            minify_loop64(
                $src,
                $len,
                $dst,
                $seed,
                $check,
                |$p| {
                    let (v0, v1, v2, v3) = $load;
                    (
                        $pack(
                            $eq(v0, $ws(v0)),
                            $eq(v1, $ws(v1)),
                            $eq(v2, $ws(v2)),
                            $eq(v3, $ws(v3)),
                        ),
                        $pack($eq(v0, $q), $eq(v1, $q), $eq(v2, $q), $eq(v3, $q)),
                        $pack($eq(v0, $bs), $eq(v1, $bs), $eq(v2, $bs), $eq(v3, $bs)),
                    )
                },
                $prefix,
            )
        };
    }
    crate::x86_sse2! {
        mod x86 {
            use super::*;
            use crate::x86_arch::*;
            #[inline(always)]
            fn seed_bits(seed: Carry) -> (u64, u64) {
                (u64::from(seed.in_string).wrapping_neg(), u64::from(seed.run && seed.parity))
            }
            #[cfg(target_arch = "x86_64")]
            pub(crate) unsafe fn minify_avx512_raw<const CHECK_UTF8: bool>(
                src: *const u8,
                len: usize,
                dst: *mut u8,
                seed: Carry,
                allow_tail_overrun: bool,
                check_eof: bool,
            ) -> Result<usize, JsonParseError> {
                if detect::avx512vbmi2() {
                    unsafe {
                        minify_avx512_vbmi2_raw::<CHECK_UTF8>(
                            src,
                            len,
                            dst,
                            seed,
                            allow_tail_overrun,
                            check_eof,
                        )
                    }
                } else {
                    unsafe { minify_avx2_raw::<CHECK_UTF8>(src, len, dst, seed, check_eof) }
                }
            }
            #[cfg(target_arch = "x86_64")]
            #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,pclmulqdq,popcnt,bmi1,bmi2,lzcnt")]
            unsafe fn minify_avx512_vbmi2_raw<const CHECK_UTF8: bool>(
                src: *const u8,
                len: usize,
                dst_base: *mut u8,
                seed: Carry,
                allow_tail_overrun: bool,
                check_eof: bool,
            ) -> Result<usize, JsonParseError> {
                let (mut dst, (mut prev_in_s, mut prev_esc)) = (dst_base, seed_bits(seed));
                unsafe {
                    let ws_tbl = _mm512_broadcast_i32x4(_mm_loadu_si128(json_scan::WS_SHUFTI.as_ptr() as _));
                    let (qv, bsv, pad_ws, ones) = (
                        _mm512_set1_epi8(b'"' as i8),
                        _mm512_set1_epi8(b'\\' as i8),
                        _mm512_set1_epi8(b' ' as i8),
                        _mm_set1_epi64x(-1),
                    );
                    let clmul = |x: u64| _mm_cvtsi128_si64(_mm_clmulepi64_si128(_mm_cvtsi64_si128(x as i64), ones, 0)) as u64;
                    let mut utf8_ck = crate::utf8::x512::Avx512Utf8Checker::new();
                    macro_rules! c512 {
                        ($v:expr) => {
                            (
                                _mm512_cmpeq_epi8_mask($v, _mm512_shuffle_epi8(ws_tbl, $v)),
                                _mm512_cmpeq_epi8_mask($v, qv),
                                _mm512_cmpeq_epi8_mask($v, bsv),
                            )
                        };
                    }
                    macro_rules! minify_pair128 {
                        ($v0:expr, $v1:expr) => {{
                            let ((ws0, q0, b0), (ws1, q1, b1)) = (c512!($v0), c512!($v1));
                            let (in0, in1) = if (b0 | b1 | prev_esc) == 0 {
                                if (q0 | q1) == 0 {
                                    (prev_in_s, prev_in_s)
                                } else {
                                    let (x0, x1) = (clmul(q0), clmul(q1));
                                    let s0 = x0 ^ prev_in_s;
                                    let s1 = x1 ^ ((s0 as i64) >> 63) as u64;
                                    prev_in_s = (((x0 ^ x1 ^ prev_in_s) as i64) >> 63) as u64;
                                    (s0, s1)
                                }
                            } else {
                                let tg0 = if (b0 | prev_esc) == 0 {
                                    q0
                                } else {
                                    q0 & !esc_parity_step(b0, &mut prev_esc)
                                };
                                let tg1 = if (b1 | prev_esc) == 0 {
                                    q1
                                } else {
                                    q1 & !esc_parity_step(b1, &mut prev_esc)
                                };
                                let (x0, x1) = (clmul(tg0), clmul(tg1));
                                let s0 = x0 ^ prev_in_s;
                                let s1 = x1 ^ ((s0 as i64) >> 63) as u64;
                                prev_in_s = (((x0 ^ x1 ^ prev_in_s) as i64) >> 63) as u64;
                                (s0, s1)
                            };
                            let (k0, k1) = (!(ws0 & !in0), !(ws1 & !in1));
                            if (k0 & k1) == u64::MAX {
                                _mm512_storeu_si512(dst as _, $v0);
                                _mm512_storeu_si512(dst.add(64) as _, $v1);
                                dst = dst.add(128);
                            } else {
                                let (c0, c1) = (k0.count_ones() as usize, k1.count_ones() as usize);
                                _mm512_storeu_si512(dst as _, _mm512_maskz_compress_epi8(k0, $v0));
                                _mm512_storeu_si512(
                                    dst.add(c0) as _,
                                    _mm512_maskz_compress_epi8(k1, $v1),
                                );
                                dst = dst.add(c0 + c1);
                            }
                        }};
                    }
                    let (mut at, end128) = (0usize, len & !127);
                    while at < end128 {
                        let (v0, v1) = (_mm512_loadu_si512(src.add(at) as _), _mm512_loadu_si512(src.add(at + 64) as _));
                        if CHECK_UTF8 {
                            let _ = utf8_ck.feed_pair(v0, v1);
                        }
                        minify_pair128!(v0, v1);
                        at += 128;
                    }
                    let tail_limit = if allow_tail_overrun { len } else { len & !63 };
                    while at < tail_limit {
                        let (rem, vm) = (len - at, if len - at >= 64 { !0u64 } else { (1u64 << (len - at)) - 1 });
                        let v = if rem >= 64 { _mm512_loadu_si512(src.add(at) as _) } else { _mm512_mask_loadu_epi8(pad_ws, vm, src.add(at) as _) };
                        if CHECK_UTF8 {
                            if _mm512_movepi8_mask(v) == 0 {
                                utf8_ck.feed_ascii();
                            } else {
                                utf8_ck.check_block(v);
                            }
                        }
                        let (ws, q, bs) = c512!(v);
                        let in_s = clmul(q & !esc_parity_step(bs, &mut prev_esc)) ^ prev_in_s;
                        prev_in_s = ((in_s as i64) >> 63) as u64;
                        let keep = !(ws & !in_s) & vm;
                        if keep != 0 {
                            _mm512_storeu_si512(dst as _, _mm512_maskz_compress_epi8(keep, v));
                            dst = dst.add(keep.count_ones() as usize);
                        }
                        at += rem.min(64);
                    }
                    if CHECK_UTF8 {
                        if at < len {
                            let mut pad = [b' '; 64];
                            core::ptr::copy_nonoverlapping(src.add(at), pad.as_mut_ptr(), len - at);
                            let v = _mm512_loadu_si512(pad.as_ptr() as _);
                            if _mm512_movepi8_mask(v) == 0 {
                                utf8_ck.feed_ascii();
                            } else {
                                utf8_ck.check_block(v);
                            }
                        }
                        if !utf8_ck.finish_ok() {
                            return Err(cold_utf8_err(src, len, at, dst_base, dst));
                        }
                    }
                    if at < len {
                        let carry = Carry { in_string: prev_in_s != 0, run: prev_esc != 0, parity: prev_esc != 0 };
                        return finish_minify_tail(src, len, at, carry, dst_base, dst, check_eof);
                    }
                    if check_eof && prev_in_s != 0 {
                        return Err(cold_unterminated_err(src, len, dst_base, dst));
                    }
                    Ok((dst as usize) - (dst_base as usize))
                }
            }
            #[cfg(all(test, target_arch = "x86_64"))]
            pub(crate) unsafe fn minify_avx512_into(bytes: &[u8], out: &mut Vec<u8>) -> Result<(), JsonParseError> {
                out.clear();
                if bytes.is_empty() { return Ok(()); }
                out.reserve(bytes.len() + 128);
                let dst = out.as_mut_ptr();
                let n = unsafe { minify_avx512_raw::<false>(bytes.as_ptr(), bytes.len(), dst, Carry::default(), true, true) }?;
                unsafe { out.set_len(n) };
                Ok(())
            }
            #[target_feature(enable = "avx2,pclmulqdq,popcnt,bmi1,bmi2,lzcnt")]
            pub(crate) unsafe fn minify_avx2_raw<const CHECK_UTF8: bool>(
                src: *const u8,
                len: usize,
                dst_base: *mut u8,
                seed: Carry,
                check_eof: bool,
            ) -> Result<usize, JsonParseError> {
                if len < 64 {
                    if CHECK_UTF8 {
                        crate::utf8::validate_utf8_str(unsafe { core::slice::from_raw_parts(src, len) })?;
                    }
                    return unsafe { minify_scalar_raw(src, len, dst_base, seed, check_eof) };
                }
                let (mut dst, (mut pis, mut pe), mut at, end128) = (dst_base, seed_bits(seed), 0usize, len & !127);
                unsafe {
                    let ws_tbl = _mm256_broadcastsi128_si256(_mm_loadu_si128(json_scan::WS_SHUFTI.as_ptr() as _));
                    let (qv, bsv) = (_mm256_set1_epi8(b'"' as i8), _mm256_set1_epi8(b'\\' as i8));
                    let mut utf8_ck = crate::utf8::x2::Avx2Utf8Checker::new();
                    let m64 = |a: __m256i, b: __m256i| u64::from(_mm256_movemask_epi8(a) as u32) | (u64::from(_mm256_movemask_epi8(b) as u32) << 32);
                    let mut cls = |p: *const u8| -> json_scan::RawBlock {
                        let (v0, v1) = (_mm256_loadu_si256(p as _), _mm256_loadu_si256(p.add(32) as _));
                        if CHECK_UTF8 {
                            let _ = utf8_ck.feed_pair(v0, v1);
                        }
                        (
                            [
                                m64(_mm256_cmpeq_epi8(v0, _mm256_shuffle_epi8(ws_tbl, v0)), _mm256_cmpeq_epi8(v1, _mm256_shuffle_epi8(ws_tbl, v1))),
                                0,
                                m64(_mm256_cmpeq_epi8(v0, qv), _mm256_cmpeq_epi8(v1, qv)),
                                m64(_mm256_cmpeq_epi8(v0, bsv), _mm256_cmpeq_epi8(v1, bsv)),
                                0, 0, 0,
                            ],
                            false,
                        )
                    };
                    while at < end128 {
                        let p0 = src.add(at);
                        let (r0, r1) = (cls(p0), cls(p0.add(64)));
                        let (_, in0, _, in1) = crate::json_scan::scan_step_pair128!(r0, r1, pe, pis, |q| json_scan::prefix_xor_clmul(q));
                        dst = emit_compressed64(p0, dst, r0.0[0] & !in0);
                        dst = emit_compressed64(p0.add(64), dst, r1.0[0] & !in1);
                        at += 128;
                    }
                    if at + 64 <= len {
                        let p = src.add(at);
                        let r = cls(p);
                        let in_s = json_scan::prefix_xor_clmul(r.0[2] & !esc_parity_step(r.0[3], &mut pe)) ^ pis;
                        pis = ((in_s as i64) >> 63) as u64;
                        dst = emit_compressed64(p, dst, r.0[0] & !in_s);
                        at += 64;
                    }
                    if CHECK_UTF8 {
                        if at < len {
                            let mut pad = [b' '; 64];
                            core::ptr::copy_nonoverlapping(src.add(at), pad.as_mut_ptr(), len - at);
                            let (v0, v1) = (
                                _mm256_loadu_si256(pad.as_ptr() as _),
                                _mm256_loadu_si256(pad.as_ptr().add(32) as _),
                            );
                            let _ = utf8_ck.feed_pair(v0, v1);
                        }
                        if !utf8_ck.finish_ok() {
                            return Err(cold_utf8_err(src, len, at, dst_base, dst));
                        }
                    }
                    let carry = Carry { in_string: pis != 0, run: pe != 0, parity: pe != 0 };
                    finish_minify_tail(src, len, at, carry, dst_base, dst, check_eof)
                }
            }
            #[cfg(test)]
            pub(crate) unsafe fn minify_avx2_into(bytes: &[u8], out: &mut Vec<u8>) -> Result<(), JsonParseError> {
                out.clear();
                if bytes.is_empty() { return Ok(()); }
                out.reserve(bytes.len() + 128);
                let dst = out.as_mut_ptr();
                let n = unsafe { minify_avx2_raw::<false>(bytes.as_ptr(), bytes.len(), dst, Carry::default(), true) }?;
                unsafe { out.set_len(n) };
                Ok(())
            }
            #[target_feature(enable = "ssse3,sse4.1,sse4.2")]
            pub(crate) unsafe fn minify_sse42_raw(src: *const u8, len: usize, dst: *mut u8, seed: Carry, check_eof: bool) -> Result<usize, JsonParseError> {
                #[target_feature(enable = "ssse3,sse4.1,sse4.2,pclmulqdq")]
                unsafe fn s_clmul(s: *const u8, l: usize, d: *mut u8, sd: Carry, ce: bool) -> Result<usize, JsonParseError> { unsafe { minify_sse42_impl::<true>(s, l, d, sd, ce) } }
                if detect::pclmulqdq() { unsafe { s_clmul(src, len, dst, seed, check_eof) } } else { unsafe { minify_sse42_impl::<false>(src, len, dst, seed, check_eof) } }
            }
            #[cfg(test)]
            pub(crate) unsafe fn minify_sse42_into(bytes: &[u8], out: &mut Vec<u8>) -> Result<(), JsonParseError> {
                out.clear();
                if bytes.is_empty() { return Ok(()); }
                out.reserve(bytes.len() + 128);
                let dst = out.as_mut_ptr();
                let n = unsafe { minify_sse42_raw(bytes.as_ptr(), bytes.len(), dst, Carry::default(), true) }?;
                unsafe { out.set_len(n) };
                Ok(())
            }
            #[inline(always)]
            unsafe fn minify_sse42_impl<const USE_CLMUL: bool>(src: *const u8, len: usize, dst: *mut u8, seed: Carry, check_eof: bool) -> Result<usize, JsonParseError> {
                unsafe {
                    let (ws_tbl, qv, bsv) = (_mm_loadu_si128(json_scan::WS_SHUFTI.as_ptr() as _), _mm_set1_epi8(b'"' as i8), _mm_set1_epi8(b'\\' as i8));
                    let pack = |a: __m128i, b: __m128i, c: __m128i, d: __m128i| json_scan::fold4(_mm_movemask_epi8(a) as u16, _mm_movemask_epi8(b) as u16, _mm_movemask_epi8(c) as u16, _mm_movemask_epi8(d) as u16);
                    run_16x4_loop!(src, len, dst, seed, check_eof, |x| if USE_CLMUL { json_scan::prefix_xor_clmul(x) } else { prefix_xor(x) }, pack, |a, b| _mm_cmpeq_epi8(a, b), qv, bsv, |v| _mm_shuffle_epi8(ws_tbl, v), |p| (_mm_loadu_si128(p as _), _mm_loadu_si128(p.add(16) as _), _mm_loadu_si128(p.add(32) as _), _mm_loadu_si128(p.add(48) as _)))
                }
            }
        }
        pub(crate) use x86::*;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    pub(super) unsafe fn minify_neon_raw<const CHECK_UTF8: bool>(
        src: *const u8,
        len: usize,
        dst: *mut u8,
        seed: Carry,
        check_eof: bool,
    ) -> Result<usize, JsonParseError> {
        use core::arch::aarch64::*;
        #[inline(always)]
        unsafe fn neon_loop<const CHECK_UTF8: bool, P: Fn(u64) -> u64 + Copy>(
            src: *const u8,
            len: usize,
            dst_base: *mut u8,
            seed: Carry,
            check_eof: bool,
            px: P,
        ) -> Result<usize, JsonParseError> {
            unsafe {
                let (ws_tbl, nib, qv, bsv) = (
                    vld1q_u8(json_scan::WS_SHUFTI.as_ptr()),
                    vdupq_n_u8(0x0F),
                    vdupq_n_u8(b'"'),
                    vdupq_n_u8(b'\\'),
                );
                let mut utf8_ck = crate::utf8::neon::NeonUtf8Checker::new();
                let (mut dst, mut at, mut carry) = (dst_base, 0usize, seed);
                while at + 64 <= len {
                    let p = src.add(at);
                    if CHECK_UTF8 {
                        let _ = utf8_ck.feed_quad_ptr(p);
                    }
                    let x = vld4q_u8(p);
                    let (v0, v1, v2, v3) = (x.0, x.1, x.2, x.3);
                    let ws = json_scan::neon_movemask_bulk(
                        vceqq_u8(v0, vqtbl1q_u8(ws_tbl, vandq_u8(v0, nib))),
                        vceqq_u8(v1, vqtbl1q_u8(ws_tbl, vandq_u8(v1, nib))),
                        vceqq_u8(v2, vqtbl1q_u8(ws_tbl, vandq_u8(v2, nib))),
                        vceqq_u8(v3, vqtbl1q_u8(ws_tbl, vandq_u8(v3, nib))),
                    );
                    let q = json_scan::neon_movemask_bulk(
                        vceqq_u8(v0, qv),
                        vceqq_u8(v1, qv),
                        vceqq_u8(v2, qv),
                        vceqq_u8(v3, qv),
                    );
                    let bs = json_scan::neon_movemask_bulk(
                        vceqq_u8(v0, bsv),
                        vceqq_u8(v1, bsv),
                        vceqq_u8(v2, bsv),
                        vceqq_u8(v3, bsv),
                    );
                    let drop = if q == 0 && !(carry.run && carry.parity) && bs == 0 {
                        if !carry.in_string { ws } else { 0 }
                    } else {
                        let (_, in_s, _) = compact_string_masks(q, bs, &mut carry, px);
                        ws & !in_s
                    };
                    dst = emit_compressed64(p, dst, drop);
                    at += 64;
                }
                if CHECK_UTF8 {
                    if at < len {
                        let mut pad = [b' '; 64];
                        core::ptr::copy_nonoverlapping(src.add(at), pad.as_mut_ptr(), len - at);
                        let _ = utf8_ck.feed_quad_ptr(pad.as_ptr());
                    }
                    if !utf8_ck.finish_ok() {
                        return Err(cold_utf8_err(src, len, at, dst_base, dst));
                    }
                }
                finish_minify_tail(src, len, at, carry, dst_base, dst, check_eof)
            }
        }
        #[target_feature(enable = "neon,aes")]
        unsafe fn neon_pmull<const CHECK_UTF8: bool>(
            src: *const u8,
            len: usize,
            dst: *mut u8,
            seed: Carry,
            check_eof: bool,
        ) -> Result<usize, JsonParseError> {
            unsafe {
                neon_loop::<CHECK_UTF8, _>(src, len, dst, seed, check_eof, |x| {
                    vmull_p64(x, !0u64) as u64
                })
            }
        }
        if crate::detect::aarch64_pmull() {
            return unsafe { neon_pmull::<CHECK_UTF8>(src, len, dst, seed, check_eof) };
        }
        unsafe { neon_loop::<CHECK_UTF8, _>(src, len, dst, seed, check_eof, prefix_xor) }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    pub(super) unsafe fn minify_wasm_raw<const CHECK_UTF8: bool>(
        src: *const u8,
        len: usize,
        dst_base: *mut u8,
        seed: Carry,
        check_eof: bool,
    ) -> Result<usize, JsonParseError> {
        use core::arch::wasm32::*;
        unsafe {
            let (ws_tbl, nib, qv, bsv) = (
                v128_load(json_scan::WS_SHUFTI.as_ptr() as _),
                u8x16_splat(0x0F),
                u8x16_splat(b'"'),
                u8x16_splat(b'\\'),
            );
            let mut utf8_ck = crate::utf8::wasm::WasmUtf8Checker::new();
            let (mut dst, mut at, mut carry) = (dst_base, 0usize, seed);
            let pack = |a: v128, b: v128, c: v128, d: v128| {
                json_scan::fold4(
                    u8x16_bitmask(a),
                    u8x16_bitmask(b),
                    u8x16_bitmask(c),
                    u8x16_bitmask(d),
                )
            };
            while at + 64 <= len {
                let p = src.add(at);
                let (v0, v1, v2, v3) = (
                    v128_load(p as _),
                    v128_load(p.add(16) as _),
                    v128_load(p.add(32) as _),
                    v128_load(p.add(48) as _),
                );
                if CHECK_UTF8 {
                    let _ = utf8_ck.feed_quad(v0, v1, v2, v3);
                }
                let ws = pack(
                    u8x16_eq(v0, u8x16_swizzle(ws_tbl, v128_and(v0, nib))),
                    u8x16_eq(v1, u8x16_swizzle(ws_tbl, v128_and(v1, nib))),
                    u8x16_eq(v2, u8x16_swizzle(ws_tbl, v128_and(v2, nib))),
                    u8x16_eq(v3, u8x16_swizzle(ws_tbl, v128_and(v3, nib))),
                );
                let q = pack(
                    u8x16_eq(v0, qv),
                    u8x16_eq(v1, qv),
                    u8x16_eq(v2, qv),
                    u8x16_eq(v3, qv),
                );
                let bs = pack(
                    u8x16_eq(v0, bsv),
                    u8x16_eq(v1, bsv),
                    u8x16_eq(v2, bsv),
                    u8x16_eq(v3, bsv),
                );
                let drop = if q == 0 && !(carry.run && carry.parity) && bs == 0 {
                    if !carry.in_string { ws } else { 0 }
                } else {
                    let (_, in_s, _) = compact_string_masks(q, bs, &mut carry, prefix_xor);
                    ws & !in_s
                };
                dst = emit_compressed64(p, dst, drop);
                at += 64;
            }
            if CHECK_UTF8 {
                if at < len {
                    let mut pad = [b' '; 64];
                    core::ptr::copy_nonoverlapping(src.add(at), pad.as_mut_ptr(), len - at);
                    let (v0, v1, v2, v3) = (
                        v128_load(pad.as_ptr() as _),
                        v128_load(pad.as_ptr().add(16) as _),
                        v128_load(pad.as_ptr().add(32) as _),
                        v128_load(pad.as_ptr().add(48) as _),
                    );
                    let _ = utf8_ck.feed_quad(v0, v1, v2, v3);
                }
                if !utf8_ck.finish_ok() {
                    return Err(cold_utf8_err(src, len, at, dst_base, dst));
                }
            }
            finish_minify_tail(src, len, at, carry, dst_base, dst, check_eof)
        }
    }
}
#[cfg(any(
    all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ),
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
use simd_min::*;
#[cfg(test)]
mod tests {
    use super::*;
    use alloc::format;
    #[test]
    fn minify_simd_paths_agree_with_scalar_across_edges_and_escapes() {
        let mut corpus = String::new();
        for i in 0..8 {
            corpus.push_str(&format!("  {{ \"id\" : {i} , \"s\" : \" keep  spaces \\t \\\" \\\\\\\\ end {i} \" , \"arr\" : [ 1 , 2 , 3 ] }} , \n"));
        }
        corpus.push_str("  \"trailing café \\\"quote\\\"\"  ");
        let bytes = corpus.as_bytes();
        for len in [
            0,
            1,
            15,
            31,
            32,
            63,
            64,
            65,
            127,
            128,
            129,
            255,
            bytes.len(),
        ] {
            let (sl, mut want, mut got) = (&bytes[..len], Vec::new(), Vec::new());
            let ok = minify_scalar_into(sl, &mut want).is_ok();
            assert_eq!(minify_bytes_into(sl, &mut got).is_ok(), ok);
            if ok {
                assert_eq!(got, want, "dispatched len={len}");
            }
            #[cfg(all(
                any(target_arch = "x86_64", target_arch = "x86"),
                target_feature = "sse2"
            ))]
            for (cond, nm, f) in [
                #[cfg(target_arch = "x86_64")]
                (
                    detect::avx512bw() && detect::pclmulqdq(),
                    "avx512bw_or_vbmi2",
                    minify_avx512_into
                        as unsafe fn(&[u8], &mut Vec<u8>) -> Result<(), JsonParseError>,
                ),
                (
                    json_scan::has_avx2_pclmulqdq(),
                    "avx2",
                    minify_avx2_into
                        as unsafe fn(&[u8], &mut Vec<u8>) -> Result<(), JsonParseError>,
                ),
                (
                    json_scan::has_sse42(),
                    "sse42",
                    minify_sse42_into
                        as unsafe fn(&[u8], &mut Vec<u8>) -> Result<(), JsonParseError>,
                ),
            ] {
                if cond {
                    got.clear();
                    assert_eq!(unsafe { f(sl, &mut got) }.is_ok(), ok, "{nm} len={len}");
                    if ok {
                        assert_eq!(got, want, "{nm} len={len}");
                    }
                }
            }
            if ok {
                let mut ip = sl.to_vec();
                let n = minify_in_place(&mut ip).unwrap();
                assert_eq!(&ip[..n], &want[..], "in_place len={len}");
            } else {
                let mut ip = sl.to_vec();
                assert!(minify_in_place(&mut ip).is_err());
            }
        }
        let mut be = alloc::vec![b' '; 60];
        be.extend_from_slice(b"\"aa\\\"  \": [ 1 , 2 ] }");
        assert!(
            minify(core::str::from_utf8(&be).unwrap())
                .unwrap()
                .as_bytes()
                .windows(6)
                .any(|w| w == b":[1,2]")
        );
        let mut ob = alloc::vec![b' '; 63];
        ob.extend_from_slice(br#"\"""#);
        let (mut a, mut b) = (Vec::new(), Vec::new());
        assert_eq!(
            minify_bytes_into(&ob, &mut a).is_ok(),
            minify_scalar_into(&ob, &mut b).is_ok()
        );
        assert!(a == b && minify("{\"a\": \"unterminated").is_err());
        let mut ws128 = String::from("{");
        ws128.push_str(&" ".repeat(260));
        ws128.push_str("\"a\"");
        ws128.push_str(&" ".repeat(70));
        ws128.push_str(":1");
        ws128.push_str(&"\n ".repeat(70));
        ws128.push('}');
        let (mut m_want, mut m_got) = (Vec::new(), Vec::new());
        minify_scalar_into(ws128.as_bytes(), &mut m_want).unwrap();
        minify_into(&ws128, &mut m_got).unwrap();
        assert_eq!(m_got, m_want);
        assert_eq!(m_got, br#"{"a":1}"#);
    }
    #[test]
    fn minify_par_and_in_place_match_sequential_large() {
        let mut s = String::from("[");
        for i in 0..8_500 {
            if i > 0 {
                s.push_str(" ,\n  ");
            }
            s.push_str(&format!(
                "{{ \"id\" : {i} , \"text\" : \"  keep \\\" {i}  \" }}"
            ));
        }
        s.push(']');
        assert!(s.len() > 262_144);
        let want = minify(&s).unwrap();
        let got = minify_par(&s).unwrap();
        assert_eq!(got, want);
        let mut ip = s.into_bytes();
        let n = minify_in_place(&mut ip).unwrap();
        assert_eq!(&ip[..n], want.as_bytes());
        let bad = format!("{want}\"unterminated");
        assert!(minify_par(&bad).is_err());
    }

    #[test]
    fn minify_bytes_checked_validates_utf8_across_128_and_256_boundaries() {
        let mut unit = Vec::new();
        for seq in ["a", "\u{00E9}", "\u{20AC}", "\u{1F99D}"] {
            for len in 0..=600usize {
                unit.clear();
                unit.extend_from_slice(b"{\"s\" : \"");
                while unit.len() < len {
                    unit.push(b'x');
                }
                unit.extend_from_slice(seq.as_bytes());
                unit.extend_from_slice(b"\" , \"n\" : 1 }");
                let want = minify(core::str::from_utf8(&unit).unwrap()).unwrap();
                let got = minify_bytes_checked(&unit).unwrap();
                assert_eq!(got, want, "valid utf8 minify len={len}");

                if seq.len() > 1 {
                    let cut_pos = unit.len() - b"\" , \"n\" : 1 }".len() - 1;
                    let mut bad = unit.clone();
                    bad.remove(cut_pos);
                    assert!(
                        minify_bytes_checked(&bad).is_err(),
                        "expected UTF-8 error at len={len}"
                    );
                }
            }
        }
        let mut reg = alloc::vec![b'"'];
        reg.extend_from_slice("é".as_bytes());
        reg.extend(core::iter::repeat_n(b'a', 260));
        reg.push(0x80);
        reg.push(b'"');
        assert!(minify_bytes_checked(&reg).is_err());

        // Verify `esc_parity_pair` matches two sequential `esc_parity_step` calls across edge patterns.
        let patterns: &[u64] = &[
            0,
            1,
            2,
            3,
            7,
            15,
            !0u64,
            !0u64 >> 1,
            !0u64 << 1,
            0x5555_5555_5555_5555,
            0xAAAA_AAAA_AAAA_AAAA,
            0x8000_0000_0000_0001,
            0xC000_0000_0000_003F,
            0xF00F_0FF0_33CC_AA55,
        ];
        for &init in &[0u64, 1u64] {
            for &b0 in patterns {
                for &b1 in patterns {
                    let mut pe_ref = init;
                    let e0_ref = json_scan::esc_parity_step(b0, &mut pe_ref);
                    let e1_ref = json_scan::esc_parity_step(b1, &mut pe_ref);
                    let mut pe_got = init;
                    let (e0_got, e1_got) = json_scan::esc_parity_pair(b0, b1, &mut pe_got);
                    assert_eq!(
                        (e0_got, e1_got, pe_got),
                        (e0_ref, e1_ref, pe_ref),
                        "esc_parity_pair mismatch init={init} b0={b0:#x} b1={b1:#x}"
                    );
                }
            }
        }

        // Verify `minify_bytes_checked_in_place` and `minify_par_bytes_checked` across > 256 KiB UTF-8 boundaries.
        let mut big = Vec::with_capacity(360_000);
        big.push(b'[');
        for i in 0..7_000 {
            if i > 0 {
                big.extend_from_slice(b" ,\n  ");
            }
            big.extend_from_slice(
                format!("{{ \"k\" : \"🦝 café 日本語 {i}\" , \"v\" : {i} }}").as_bytes(),
            );
        }
        big.push(b']');
        assert!(big.len() > 262_144);
        let expected = minify(core::str::from_utf8(&big).unwrap()).unwrap();
        assert_eq!(minify_par_bytes_checked(&big).unwrap(), expected);
        let mut ip_checked = big.clone();
        let n_ip = minify_bytes_checked_in_place(&mut ip_checked).unwrap();
        assert_eq!(&ip_checked[..n_ip], expected.as_bytes());

        // Inject invalid UTF-8 right across a 4096-byte boundary inside a string.
        let mut bad_big = big.clone();
        let mut inject = 4096;
        while inject < bad_big.len() && bad_big[inject] != b'c' {
            inject += 1;
        }
        bad_big[inject] = 0xFF;
        assert!(minify_par_bytes_checked(&bad_big).is_err());
        assert!(minify_bytes_checked_in_place(&mut bad_big).is_err());
    }
}
