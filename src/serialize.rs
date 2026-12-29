// SPDX-License-Identifier: AGPL-3.0-only

//! Fast SIMD/SWAR JSON string escaping and `std` integer/float byte formatting.
crate::x86_sse2! {
    use crate::detect;
    pub(crate) const MODE_AVX2: u8 = 1;
    pub(crate) const MODE_AVX512: u8 = 2;
}
use crate::dtoa::{
    DIGITS2, F64_BUF_SLACK, to_bcd8, write_f64_bits_raw, write_f64_pair_ptr, write_f64_raw,
};
use crate::tape::{FlatArena, FlatValue};
use crate::tape::{
    LEN28_MASK, TAG_ARRAY, TAG_F64, TAG_FALSE, TAG_I64_EXT, TAG_I64_INLINE, TAG_NULL,
    TAG_STR_BORROWED, TAG_STR_BORROWED_LONG, TAG_STR_OWNED, TAG_STR_OWNED_LONG, TAG_TRUE,
    TAG_U64_EXT, Tape,
};
#[cfg(feature = "dom")]
use crate::value::{Arena, Value};
use alloc::{string::String, vec::Vec};
pub(crate) const DIGITS2_REF: &[u8; 200] = DIGITS2;
const HEX_UPPER: &[u8; 16] = b"0123456789ABCDEF";
pub(crate) const MODE_GENERIC: u8 = 0;
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
pub(crate) const MODE_NEON: u8 = 3;
#[inline(always)]
fn needs_escape_byte(b: u8) -> bool {
    b < 0x20 || b == b'"' || b == b'\\'
}
#[inline(always)]
fn swar_has_escape_le(w: u64) -> u64 {
    let lt20 = w.wrapping_sub(0x2020_2020_2020_2020) & !w;
    let xq = w ^ 0x2222_2222_2222_2222;
    let q = xq.wrapping_sub(0x0101_0101_0101_0101) & !xq;
    let xb = w ^ 0x5C5C_5C5C_5C5C_5C5C;
    let b = xb.wrapping_sub(0x0101_0101_0101_0101) & !xb;
    (lt20 | q | b) & 0x8080_8080_8080_8080
}
#[inline]
fn find_next_escape_swar(bytes: &[u8]) -> Option<usize> {
    let mut at = 0usize;
    while at + 8 <= bytes.len() {
        let w = u64::from_le(unsafe { (bytes.as_ptr().add(at) as *const u64).read_unaligned() });
        let m = swar_has_escape_le(w);
        if m != 0 {
            return Some(at + (m.trailing_zeros() >> 3) as usize);
        }
        at += 8;
    }
    bytes[at..]
        .iter()
        .position(|&b| needs_escape_byte(b))
        .map(|p| at + p)
}
#[allow(unused_macros)]
macro_rules! def_find_esc_loop {
    ($vis:vis unsafe fn $fn_name:ident $([$($feat:meta)*])?, $w:expr, $init:expr, $step:expr) => {
        $($(#[$feat])*)?
        $vis unsafe fn $fn_name(bytes: &[u8]) -> Option<usize> {
            let (ctx, mut at) = ($init, 0usize);
            while at + $w <= bytes.len() {
                if let Some(rel) = unsafe { $step(&ctx, bytes.as_ptr().add(at)) } {
                    return Some(at + rel);
                }
                at += $w;
            }
            find_next_escape_swar(&bytes[at..]).map(|p| at + p)
        }
    };
    ($vis:vis fn $fn_name:ident $([$($feat:meta)*])?, $w:expr, $init:expr, $step:expr) => {
        $($(#[$feat])*)?
        $vis fn $fn_name(bytes: &[u8]) -> Option<usize> {
            let (ctx, mut at) = ($init, 0usize);
            while at + $w <= bytes.len() {
                if let Some(rel) = unsafe { $step(&ctx, bytes.as_ptr().add(at)) } {
                    return Some(at + rel);
                }
                at += $w;
            }
            find_next_escape_swar(&bytes[at..]).map(|p| at + p)
        }
    };
}
crate::x86_sse2! {
mod x86_esc {
    use super::*;
    pub(super) use crate::x86_arch::*;
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn esc_mask_512(v: __m512i, ctrl: __m512i, q: __m512i, bs: __m512i) -> u64 {
        unsafe {
            _mm512_cmplt_epu8_mask(v, ctrl)
                | _mm512_cmpeq_epi8_mask(v, q)
                | _mm512_cmpeq_epi8_mask(v, bs)
        }
    }
    #[cfg(target_arch = "x86_64")]
    def_find_esc_loop!(
        pub(super) unsafe fn find_avx512 [target_feature(enable = "avx512f,avx512bw")], 64,
        (_mm512_set1_epi8(0x20), _mm512_set1_epi8(b'"' as i8), _mm512_set1_epi8(b'\\' as i8)),
        |ctx: &(__m512i, __m512i, __m512i), p: *const u8| {
            let m = esc_mask_512(_mm512_loadu_si512(p as *const __m512i), ctx.0, ctx.1, ctx.2);
            (m != 0).then(|| m.trailing_zeros() as usize)
        }
    );
    macro_rules! def_x86_find {
        ($name:ident, $feat:literal, $w:expr, $ty:ty, $sp:ident, $ld:ident, $mx:ident, $eq:ident, $or:ident, $mk:ident) => {
            def_find_esc_loop!(
                pub(super) unsafe fn $name [target_feature(enable = $feat)], $w,
                ($sp(0x1F), $sp(b'"' as i8), $sp(b'\\' as i8)),
                |ctx: &($ty, $ty, $ty), p: *const u8| {
                    let v = $ld(p as *const $ty);
                    let m = $mk($or($eq($mx(v, ctx.0), ctx.0), $or($eq(v, ctx.1), $eq(v, ctx.2)))) as u32;
                    (m != 0).then(|| m.trailing_zeros() as usize)
                }
            );
        };
    }
    def_x86_find!(find_avx2, "avx2", 32, __m256i, _mm256_set1_epi8, _mm256_loadu_si256, _mm256_max_epu8, _mm256_cmpeq_epi8, _mm256_or_si256, _mm256_movemask_epi8);
    def_x86_find!(find_sse2, "sse2", 16, __m128i, _mm_set1_epi8, _mm_loadu_si128, _mm_max_epu8, _mm_cmpeq_epi8, _mm_or_si128, _mm_movemask_epi8);
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,bmi1,popcnt")]
    pub(super) unsafe fn write_quoted_avx512<const COLON: bool>(
        out: &mut RawBuf<'_>,
        bytes: &[u8],
    ) {
        let len = bytes.len();
        out.ensure(len + 68);
        unsafe {
            let (mut p, mut src, mut rem) = (out.ptr, bytes.as_ptr(), len);
            *p = b'"';
            p = p.add(1);
            let (ctrl, q, bs) = (
                _mm512_set1_epi8(0x20),
                _mm512_set1_epi8(b'"' as i8),
                _mm512_set1_epi8(b'\\' as i8),
            );
            while rem >= 64 {
                let v = _mm512_loadu_si512(src as *const __m512i);
                let m = esc_mask_512(v, ctrl, q, bs);
                if m != 0 {
                    return bail_to_slow::<COLON, MODE_AVX512>(out, p, src, rem, m.trailing_zeros() as usize);
                }
                _mm512_storeu_si512(p as *mut __m512i, v);
                src = src.add(64);
                p = p.add(64);
                rem -= 64;
            }
            if rem > 0 {
                let mask = u64::MAX >> (64 - rem);
                let v = _mm512_maskz_loadu_epi8(mask, src as *const i8);
                let m = esc_mask_512(v, ctrl, q, bs) & mask;
                if m != 0 {
                    return bail_to_slow::<COLON, MODE_AVX512>(out, p, src, rem, m.trailing_zeros() as usize);
                }
                _mm512_storeu_si512(p as *mut __m512i, v);
                p = p.add(rem);
            }
            finish_quote::<COLON>(out, p);
        }
    }
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
    pub(super) unsafe fn write_quoted_avx2<const COLON: bool>(out: &mut RawBuf<'_>, bytes: &[u8]) {
        let len = bytes.len();
        out.ensure(len + 12);
        unsafe {
            let mut p = out.ptr;
            *p = b'"';
            p = p.add(1);
            let (ctrl, q, bs, mut i) = (
                _mm256_set1_epi8(0x1F),
                _mm256_set1_epi8(b'"' as i8),
                _mm256_set1_epi8(b'\\' as i8),
                0usize,
            );
            while i + 32 <= len {
                let v = _mm256_loadu_si256(bytes.as_ptr().add(i) as *const __m256i);
                let m = _mm256_movemask_epi8(_mm256_or_si256(
                    _mm256_cmpeq_epi8(_mm256_max_epu8(v, ctrl), ctrl),
                    _mm256_or_si256(_mm256_cmpeq_epi8(v, q), _mm256_cmpeq_epi8(v, bs)),
                )) as u32;
                if m != 0 {
                    return bail_to_slow::<COLON, MODE_AVX2>(
                        out,
                        p,
                        bytes.as_ptr().add(i),
                        len - i,
                        m.trailing_zeros() as usize,
                    );
                }
                _mm256_storeu_si256(p as *mut __m256i, v);
                p = p.add(32);
                i += 32;
            }
            if i + 16 <= len {
                let v = _mm_loadu_si128(bytes.as_ptr().add(i) as *const __m128i);
                let (c16, q16, b16) = (_mm256_castsi256_si128(ctrl), _mm256_castsi256_si128(q), _mm256_castsi256_si128(bs));
                let m = _mm_movemask_epi8(_mm_or_si128(
                    _mm_cmpeq_epi8(_mm_max_epu8(v, c16), c16),
                    _mm_or_si128(_mm_cmpeq_epi8(v, q16), _mm_cmpeq_epi8(v, b16)),
                )) as u32;
                if m != 0 {
                    return bail_to_slow::<COLON, MODE_AVX2>(out, p, bytes.as_ptr().add(i), len - i, m.trailing_zeros() as usize);
                }
                _mm_storeu_si128(p as *mut __m128i, v);
                p = p.add(16);
                i += 16;
            }
            if i + 8 <= len {
                let w = u64::from_le((bytes.as_ptr().add(i) as *const u64).read_unaligned());
                let m = swar_has_escape_le(w);
                if m != 0 {
                    return bail_to_slow::<COLON, MODE_AVX2>(out, p, bytes.as_ptr().add(i), len - i, (m.trailing_zeros() >> 3) as usize);
                }
                (p as *mut u64).write_unaligned(w.to_le());
                p = p.add(8);
                i += 8;
            }
            finish_quoted_tail::<COLON, MODE_AVX2>(out, p, &bytes[i..]);
        }
    }
}
}
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
def_find_esc_loop!(
    fn find_next_escape_neon,
    16,
    unsafe {
        (
            core::arch::aarch64::vdupq_n_u8(0x20),
            core::arch::aarch64::vdupq_n_u8(b'"'),
            core::arch::aarch64::vdupq_n_u8(b'\\'),
        )
    },
    |ctx: &(
        core::arch::aarch64::uint8x16_t,
        core::arch::aarch64::uint8x16_t,
        core::arch::aarch64::uint8x16_t
    ),
     p: *const u8| {
        use core::arch::aarch64::*;
        let v = vld1q_u8(p);
        let m = vorrq_u8(
            vcltq_u8(v, ctx.0),
            vorrq_u8(vceqq_u8(v, ctx.1), vceqq_u8(v, ctx.2)),
        );
        (vmaxvq_u8(m) != 0).then(|| {
            (vget_lane_u64::<0>(vreinterpret_u64_u8(vshrn_n_u16::<4>(vreinterpretq_u16_u8(
                m,
            ))))
            .trailing_zeros()
                >> 2) as usize
        })
    }
);
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
def_find_esc_loop!(
    fn find_next_escape_wasm,
    16,
    {
        (
            core::arch::wasm32::u8x16_splat(0x20),
            core::arch::wasm32::u8x16_splat(b'"'),
            core::arch::wasm32::u8x16_splat(b'\\'),
        )
    },
    |ctx: &(
        core::arch::wasm32::v128,
        core::arch::wasm32::v128,
        core::arch::wasm32::v128
    ),
     p: *const u8| {
        use core::arch::wasm32::*;
        let v = v128_load(p as *const v128);
        let m = u8x16_bitmask(v128_or(
            u8x16_lt(v, ctx.0),
            v128_or(u8x16_eq(v, ctx.1), u8x16_eq(v, ctx.2)),
        ));
        (m != 0).then(|| m.trailing_zeros() as usize)
    }
);
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
unsafe fn write_quoted_neon<const COLON: bool>(out: &mut RawBuf<'_>, bytes: &[u8]) {
    use core::arch::aarch64::*;
    let len = bytes.len();
    out.ensure(len + 20);
    unsafe {
        let mut p = out.ptr;
        *p = b'"';
        p = p.add(1);
        let (ctrl, q, bs, mut i) = (
            vdupq_n_u8(0x20),
            vdupq_n_u8(b'"'),
            vdupq_n_u8(b'\\'),
            0usize,
        );
        while i + 16 <= len {
            let v = vld1q_u8(bytes.as_ptr().add(i));
            let m = vorrq_u8(vcltq_u8(v, ctrl), vorrq_u8(vceqq_u8(v, q), vceqq_u8(v, bs)));
            if vmaxvq_u8(m) != 0 {
                let nib = vget_lane_u64::<0>(vreinterpret_u64_u8(vshrn_n_u16::<4>(
                    vreinterpretq_u16_u8(m),
                )));
                return bail_to_slow::<COLON, MODE_NEON>(
                    out,
                    p,
                    bytes.as_ptr().add(i),
                    len - i,
                    (nib.trailing_zeros() >> 2) as usize,
                );
            }
            vst1q_u8(p, v);
            p = p.add(16);
            i += 16;
        }
        finish_quoted_tail::<COLON, MODE_NEON>(out, p, &bytes[i..]);
    }
}
#[inline]
pub(crate) fn find_next_escape(bytes: &[u8]) -> Option<usize> {
    crate::dispatch_arch!(
        avx512(bytes.len() >= 64) => unsafe { x86_esc::find_avx512(bytes) },
        avx2(bytes.len() >= 32) => unsafe { x86_esc::find_avx2(bytes) },
        sse(bytes.len() >= 16) => unsafe { x86_esc::find_sse2(bytes) },
        neon(bytes.len() >= 16) => find_next_escape_neon(bytes),
        wasm(bytes.len() >= 16) => find_next_escape_wasm(bytes),
        scalar => find_next_escape_swar(bytes),
    )
}
#[inline(always)]
fn find_next_escape_mode<const MODE: u8>(bytes: &[u8]) -> Option<usize> {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if MODE == MODE_AVX512 && bytes.len() >= 64 {
        return unsafe { x86_esc::find_avx512(bytes) };
    }
    #[cfg(all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ))]
    if (MODE == MODE_AVX2 || MODE == MODE_AVX512) && bytes.len() >= 32 {
        return unsafe { x86_esc::find_avx2(bytes) };
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if MODE == MODE_NEON && bytes.len() >= 16 {
        return find_next_escape_neon(bytes);
    }
    find_next_escape(bytes)
}
#[inline(always)]
const fn simple_esc_byte(b: u8) -> Option<u8> {
    Some(match b {
        b'"' => b'"',
        b'\\' => b'\\',
        b'\n' => b'n',
        b'\r' => b'r',
        b'\t' => b't',
        0x08 => b'b',
        0x0C => b'f',
        _ => return None,
    })
}
#[inline]
pub(crate) fn escape_seq(b: u8, buf: &mut [u8; 6]) -> &[u8] {
    if let Some(second) = simple_esc_byte(b) {
        buf[0] = b'\\';
        buf[1] = second;
        &buf[..2]
    } else {
        buf[..4].copy_from_slice(b"\\u00");
        buf[4] = HEX_UPPER[(b >> 4) as usize];
        buf[5] = HEX_UPPER[(b & 0xF) as usize];
        buf
    }
}
#[cfg(feature = "std")]
type RawFlushFn = unsafe fn(*mut (), &[u8]) -> std::io::Result<()>;

#[cfg(feature = "std")]
pub(crate) struct RawSinkState {
    ctx: *mut (),
    flush_fn: RawFlushFn,
    io_err: Option<std::io::Error>,
}

#[cfg(feature = "std")]
impl RawSinkState {
    #[inline]
    pub(crate) fn new<W: std::io::Write>(writer: &mut W) -> Self {
        unsafe fn flush_trampoline<W: std::io::Write>(
            ctx: *mut (),
            bytes: &[u8],
        ) -> std::io::Result<()> {
            unsafe { (&mut *(ctx as *mut W)).write_all(bytes) }
        }
        Self {
            ctx: writer as *mut W as *mut (),
            flush_fn: flush_trampoline::<W>,
            io_err: None,
        }
    }
}

pub(crate) struct RawBuf<'a> {
    vec: &'a mut Vec<u8>,
    pub(crate) ptr: *mut u8,
    pub(crate) end: *mut u8,
    #[cfg(feature = "std")]
    sink: Option<&'a mut RawSinkState>,
}
macro_rules! rawbuf_num_writers {
    ($($fn_name:ident($ty:ty, $slack:expr, $ptr_fn:ident)),* $(,)?) => {$(
        #[inline(always)] pub(crate) fn $fn_name(&mut self, v: $ty) { self.ensure($slack); self.ptr = unsafe { $ptr_fn(self.ptr, v) }; }
    )*};
}
impl<'a> RawBuf<'a> {
    #[inline]
    pub(crate) fn new(vec: &'a mut Vec<u8>, extra_hint: usize) -> Self {
        let base_len = vec.len();
        vec.reserve(extra_hint.saturating_add(128));
        Self {
            ptr: unsafe { vec.as_mut_ptr().add(base_len) },
            end: unsafe { vec.as_mut_ptr().add(vec.capacity()) },
            vec,
            #[cfg(feature = "std")]
            sink: None,
        }
    }
    #[inline(always)]
    pub(crate) fn with_slack(vec: &'a mut Vec<u8>, need: usize) -> Self {
        let base_len = vec.len();
        if vec.capacity() - base_len < need {
            crate::bpath_prim::vec_reserve_cold(vec, need.saturating_add(128));
        }
        Self {
            ptr: unsafe { vec.as_mut_ptr().add(base_len) },
            end: unsafe { vec.as_mut_ptr().add(vec.capacity()) },
            vec,
            #[cfg(feature = "std")]
            sink: None,
        }
    }
    #[cfg(feature = "std")]
    #[inline]
    pub(crate) fn with_sink(
        vec: &'a mut Vec<u8>,
        sink: &'a mut RawSinkState,
        chunk_cap: usize,
    ) -> Self {
        vec.clear();
        let cap = chunk_cap.max(4096);
        vec.reserve(cap.saturating_add(256));
        Self {
            ptr: vec.as_mut_ptr(),
            end: unsafe { vec.as_mut_ptr().add(vec.capacity()) },
            vec,
            sink: Some(sink),
        }
    }
    #[inline(always)]
    pub(crate) fn ensure(&mut self, need: usize) {
        if (self.end as usize).wrapping_sub(self.ptr as usize) < need {
            self.grow(need);
        }
    }
    #[cold]
    #[inline(never)]
    fn grow(&mut self, need: usize) {
        let written = (self.ptr as usize) - (self.vec.as_ptr() as usize);
        #[cfg(feature = "std")]
        if let Some(sink) = self.sink.as_deref_mut() {
            if written > 0 {
                if sink.io_err.is_none() {
                    let slice = unsafe { core::slice::from_raw_parts(self.vec.as_ptr(), written) };
                    if let Err(e) = unsafe { (sink.flush_fn)(sink.ctx, slice) } {
                        sink.io_err = Some(e);
                    }
                }
                self.ptr = self.vec.as_mut_ptr();
            }
            if self.vec.capacity() < need.saturating_add(128) {
                unsafe { self.vec.set_len(0) };
                self.vec.reserve(need.saturating_add(128));
                self.ptr = self.vec.as_mut_ptr();
                self.end = unsafe { self.vec.as_mut_ptr().add(self.vec.capacity()) };
            }
            if (self.end as usize).wrapping_sub(self.ptr as usize) < need {
                unsafe { core::hint::unreachable_unchecked() };
            }
            return;
        }
        unsafe { self.vec.set_len(written) };
        self.vec.reserve(need.saturating_add(128));
        self.ptr = unsafe { self.vec.as_mut_ptr().add(written) };
        self.end = unsafe { self.vec.as_mut_ptr().add(vec_cap(self.vec)) };
        if (self.end as usize).wrapping_sub(self.ptr as usize) < need {
            // SAFETY: `Vec::reserve(need + 128)` guarantees `capacity() - written >= need + 128 >= need`.
            unsafe { core::hint::unreachable_unchecked() };
        }
    }
    #[inline(always)]
    pub(crate) fn write_byte(&mut self, b: u8) {
        self.ensure(1);
        unsafe {
            *self.ptr = b;
            self.ptr = self.ptr.add(1);
        }
    }
    #[inline(always)]
    pub(crate) fn write_bytes_short(&mut self, s: &[u8]) {
        self.ensure(s.len().max(4));
        unsafe {
            core::ptr::copy_nonoverlapping(s.as_ptr(), self.ptr, s.len());
            self.ptr = self.ptr.add(s.len());
        }
    }
    #[inline(always)]
    pub(crate) fn write_bytes_with_slack(&mut self, s: &[u8], slack: usize) {
        self.ensure(s.len().saturating_add(slack));
        unsafe {
            core::ptr::copy_nonoverlapping(s.as_ptr(), self.ptr, s.len());
            self.ptr = self.ptr.add(s.len());
        }
    }
    rawbuf_num_writers!(
        write_u64_raw(u64, 24, write_u64_ptr),
        write_i64_raw(i64, 24, write_i64_ptr),
        write_f64_raw(f64, F64_BUF_SLACK, write_f64_raw)
    );
    #[inline(always)]
    pub(crate) unsafe fn write_quoted_borrowed<const COLON: bool>(
        &mut self,
        input_bytes: &[u8],
        start: usize,
        len: usize,
    ) {
        let copy_len = len + 2;
        unsafe {
            let src = input_bytes.as_ptr().add(start - 1);
            if copy_len <= 8 && start + 7 <= input_bytes.len() {
                self.ensure(18);
                (self.ptr as *mut u64).write_unaligned((src as *const u64).read_unaligned());
            } else if copy_len <= 16 && start + 15 <= input_bytes.len() {
                self.ensure(18);
                (self.ptr as *mut u128).write_unaligned((src as *const u128).read_unaligned());
            } else if copy_len <= 32 && start + 31 <= input_bytes.len() {
                self.ensure(34);
                (self.ptr as *mut u128).write_unaligned((src as *const u128).read_unaligned());
                (self.ptr.add(16) as *mut u128)
                    .write_unaligned((src.add(16) as *const u128).read_unaligned());
            } else if copy_len <= 64 && start + 63 <= input_bytes.len() {
                self.ensure(66);
                for k in 0..4 {
                    (self.ptr.add(k * 16) as *mut u128)
                        .write_unaligned((src.add(k * 16) as *const u128).read_unaligned());
                }
            } else {
                self.ensure(copy_len + 2);
                core::ptr::copy_nonoverlapping(src, self.ptr, copy_len);
            }
            finish_quote_only_colon::<COLON>(self, self.ptr.add(copy_len));
        }
    }
    #[inline]
    pub(crate) fn finish(self) {
        unsafe {
            self.vec
                .set_len((self.ptr as usize) - (self.vec.as_ptr() as usize))
        };
    }
    #[cfg(feature = "std")]
    #[inline]
    pub(crate) fn finish_writer(self) -> std::io::Result<()> {
        let written = (self.ptr as usize) - (self.vec.as_ptr() as usize);
        unsafe { self.vec.set_len(0) };
        if let Some(sink) = self.sink {
            if let Some(e) = sink.io_err.take() {
                return Err(e);
            }
            if written > 0 {
                let slice = unsafe { core::slice::from_raw_parts(self.vec.as_ptr(), written) };
                unsafe { (sink.flush_fn)(sink.ctx, slice) }?;
            }
        }
        Ok(())
    }
}
#[inline(always)]
fn vec_cap(v: &Vec<u8>) -> usize {
    v.capacity()
}
#[inline(always)]
unsafe fn finish_quote_only_colon<const COLON: bool>(out: &mut RawBuf<'_>, mut p: *mut u8) {
    unsafe {
        if COLON {
            *p = b':';
            p = p.add(1);
        }
        out.ptr = p;
    }
}
#[inline(always)]
unsafe fn finish_quote<const COLON: bool>(out: &mut RawBuf<'_>, mut p: *mut u8) {
    unsafe {
        *p = b'"';
        p = p.add(1);
        finish_quote_only_colon::<COLON>(out, p);
    }
}
#[cfg(target_endian = "little")]
#[inline(always)]
unsafe fn write_bcd8_full(dst: *mut u8, val: u64) -> *mut u8 {
    unsafe {
        (dst as *mut u64).write_unaligned(to_bcd8(val).wrapping_add(0x3030_3030_3030_3030).to_le());
        dst.add(8)
    }
}
#[cfg(target_endian = "little")]
#[inline(always)]
unsafe fn write_bcd8_trimmed(dst: *mut u8, val: u64) -> *mut u8 {
    let bcd = to_bcd8(val);
    let skip = (bcd.trailing_zeros() >> 3) as usize;
    unsafe {
        (dst as *mut u64)
            .write_unaligned((bcd.wrapping_add(0x3030_3030_3030_3030) >> (skip * 8)).to_le());
        dst.add(8 - skip)
    }
}
#[inline(always)]
pub(crate) unsafe fn write_i64_ptr(dst: *mut u8, n: i64) -> *mut u8 {
    unsafe {
        *dst = b'-';
        write_u64_ptr(dst.add(usize::from(n < 0)), n.unsigned_abs())
    }
}
#[inline(always)]
pub(crate) unsafe fn write_u64_ptr(dst: *mut u8, n: u64) -> *mut u8 {
    unsafe {
        if n < 10 {
            *dst = b'0' + n as u8;
            return dst.add(1);
        }
        if n < 100 {
            let i = (n as usize) * 2;
            (dst as *mut u16)
                .write_unaligned((DIGITS2.as_ptr().add(i) as *const u16).read_unaligned());
            return dst.add(2);
        }
        if n < 10_000 {
            let hi = ((n * 5243) >> 19) as usize;
            let lo = (n as usize) - hi * 100;
            let p = if hi >= 10 {
                (dst as *mut u16)
                    .write_unaligned((DIGITS2.as_ptr().add(hi * 2) as *const u16).read_unaligned());
                dst.add(2)
            } else {
                *dst = b'0' + hi as u8;
                dst.add(1)
            };
            (p as *mut u16)
                .write_unaligned((DIGITS2.as_ptr().add(lo * 2) as *const u16).read_unaligned());
            return p.add(2);
        }
        #[cfg(target_endian = "little")]
        {
            if n < 100_000_000 {
                return write_bcd8_trimmed(dst, n);
            }
            let hi = ((u128::from(n >> 8) * 0xabcc_7711_8461_cefdu128) >> 82) as u64;
            if n < 10_000_000_000_000_000 {
                let p = write_bcd8_trimmed(dst, hi);
                return write_bcd8_full(p, n - hi * 100_000_000);
            }
            let hi2 = ((u128::from(hi >> 8) * 0xabcc_7711_8461_cefdu128) >> 82) as u64;
            let p1 = write_bcd8_trimmed(dst, hi2);
            let p2 = write_bcd8_full(p1, hi - hi2 * 100_000_000);
            write_bcd8_full(p2, n - hi * 100_000_000)
        }
        #[cfg(not(target_endian = "little"))]
        {
            let (mut n, mut buf, mut pos) = (n, [0u8; 20], 20usize);
            while n >= 100 {
                let rem = (n % 100) as usize * 2;
                n /= 100;
                pos -= 2;
                buf[pos..pos + 2].copy_from_slice(&DIGITS2[rem..rem + 2]);
            }
            if n >= 10 {
                let i = n as usize * 2;
                pos -= 2;
                buf[pos..pos + 2].copy_from_slice(&DIGITS2[i..i + 2]);
            } else {
                pos -= 1;
                buf[pos] = b'0' + n as u8;
            }
            core::ptr::copy_nonoverlapping(buf.as_ptr().add(pos), dst, 20 - pos);
            dst.add(20 - pos)
        }
    }
}
const ESC_LUT: [u64; 256] = {
    let (mut lut, mut b) = ([0u64; 256], 0usize);
    while b < 32 {
        let (len, w) = match b as u8 {
            0x08 => (2u64, u16::from_le_bytes(*b"\\b") as u64),
            0x0C => (2u64, u16::from_le_bytes(*b"\\f") as u64),
            b'\n' => (2u64, u16::from_le_bytes(*b"\\n") as u64),
            b'\r' => (2u64, u16::from_le_bytes(*b"\\r") as u64),
            b'\t' => (2u64, u16::from_le_bytes(*b"\\t") as u64),
            _ => {
                let mut arr = [0u8; 8];
                arr[0] = b'\\';
                arr[1] = b'u';
                arr[2] = b'0';
                arr[3] = b'0';
                arr[4] = HEX_UPPER[b >> 4];
                arr[5] = HEX_UPPER[b & 0xF];
                (6u64, u64::from_le_bytes(arr))
            }
        };
        lut[b] = w | (len << 56);
        b += 1;
    }
    lut[b'"' as usize] = (u16::from_le_bytes(*b"\\\"") as u64) | (2u64 << 56);
    lut[b'\\' as usize] = (u16::from_le_bytes(*b"\\\\") as u64) | (2u64 << 56);
    lut
};
#[inline(always)]
unsafe fn write_escape_unchecked(p: *mut u8, b: u8) -> *mut u8 {
    let entry = ESC_LUT[b as usize];
    unsafe {
        (p as *mut u64).write_unaligned((entry & 0x00FF_FFFF_FFFF_FFFF).to_le());
        p.add((entry >> 56) as usize)
    }
}
#[cold]
#[inline(never)]
unsafe fn bail_to_slow<const COLON: bool, const MODE: u8>(
    out: &mut RawBuf<'_>,
    p: *mut u8,
    src: *const u8,
    rem: usize,
    first: usize,
) {
    unsafe {
        if first > 0 {
            core::ptr::copy_nonoverlapping(src, p, first);
        }
        out.ptr = p.add(first);
        write_quoted_escape_slow::<COLON, false, MODE>(
            out,
            core::slice::from_raw_parts(src.add(first), rem - first),
        );
    }
}
#[cold]
#[inline(never)]
fn write_quoted_escape_slow<const COLON: bool, const NEED_OPEN: bool, const MODE: u8>(
    out: &mut RawBuf<'_>,
    mut rest: &[u8],
) {
    out.ensure(rest.len().saturating_mul(6) + 8);
    unsafe {
        let mut p = out.ptr;
        if NEED_OPEN {
            *p = b'"';
            p = p.add(1);
        }
        while let Some(rel) = find_next_escape_mode::<MODE>(rest) {
            if rel > 0 {
                core::ptr::copy_nonoverlapping(rest.as_ptr(), p, rel);
                p = p.add(rel);
            }
            p = write_escape_unchecked(p, rest[rel]);
            rest = &rest[rel + 1..];
        }
        if !rest.is_empty() {
            core::ptr::copy_nonoverlapping(rest.as_ptr(), p, rest.len());
            p = p.add(rest.len());
        }
        finish_quote::<COLON>(out, p);
    }
}
#[inline(always)]
unsafe fn finish_quoted_tail<const COLON: bool, const MODE: u8>(
    out: &mut RawBuf<'_>,
    mut p: *mut u8,
    tail: &[u8],
) {
    unsafe {
        for (idx, &b) in tail.iter().enumerate() {
            if needs_escape_byte(b) {
                out.ptr = p;
                write_quoted_escape_slow::<COLON, false, MODE>(out, &tail[idx..]);
                return;
            }
            *p = b;
            p = p.add(1);
        }
        finish_quote::<COLON>(out, p);
    }
}
#[inline]
pub(crate) fn write_comma_nl_indent(out: &mut RawBuf<'_>, need_comma: bool, indent: usize) {
    const SPACES32: [u8; 32] = [b' '; 32];
    let spaces = indent * 2;
    out.ensure(spaces.max(32) + 4);
    unsafe {
        let mut p = out.ptr;
        if need_comma {
            *p = b',';
            p = p.add(1);
        }
        *p = b'\n';
        let dst = p.add(1);
        if spaces <= 30 {
            core::ptr::copy_nonoverlapping(SPACES32.as_ptr(), dst, 32);
        } else {
            core::ptr::write_bytes(dst, b' ', spaces);
        }
        out.ptr = dst.add(spaces);
    }
}
#[inline(always)]
fn write_quoted_generic<const COLON: bool, const MODE: u8>(out: &mut RawBuf<'_>, bytes: &[u8]) {
    let len = bytes.len();
    out.ensure(len + 4);
    unsafe {
        let (mut p, mut i) = (out.ptr, 0usize);
        *p = b'"';
        p = p.add(1);
        while i + 8 <= len {
            let w = u64::from_le((bytes.as_ptr().add(i) as *const u64).read_unaligned());
            let m = swar_has_escape_le(w);
            if m != 0 {
                return bail_to_slow::<COLON, MODE>(
                    out,
                    p,
                    bytes.as_ptr().add(i),
                    len - i,
                    (m.trailing_zeros() >> 3) as usize,
                );
            }
            (p as *mut u64).write_unaligned(w.to_le());
            p = p.add(8);
            i += 8;
        }
        finish_quoted_tail::<COLON, MODE>(out, p, &bytes[i..]);
    }
}
#[inline(always)]
pub(crate) unsafe fn write_quoted_runtime<const COLON: bool>(
    out: &mut RawBuf<'_>,
    s: &str,
    mode: u8,
) {
    let _ = mode;
    if s.len() < 16 {
        unsafe { write_quoted_mode::<COLON, MODE_GENERIC>(out, s) };
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if mode == MODE_AVX512 {
        unsafe { x86_esc::write_quoted_avx512::<COLON>(out, s.as_bytes()) };
        return;
    }
    #[cfg(all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ))]
    if mode == MODE_AVX2 {
        unsafe { x86_esc::write_quoted_avx2::<COLON>(out, s.as_bytes()) };
        return;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if mode == MODE_NEON {
        unsafe { write_quoted_neon::<COLON>(out, s.as_bytes()) };
        return;
    }
    write_quoted_generic::<COLON, MODE_GENERIC>(out, s.as_bytes());
}
#[inline(always)]
pub(crate) unsafe fn write_quoted_mode<const COLON: bool, const MODE: u8>(
    out: &mut RawBuf<'_>,
    s: &str,
) {
    let bytes = s.as_bytes();
    if bytes.len() < 8 {
        out.ensure(12);
        unsafe {
            *out.ptr = b'"';
            finish_quoted_tail::<COLON, MODE>(out, out.ptr.add(1), bytes);
        }
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if MODE == MODE_AVX512 && bytes.len() >= 16 {
        unsafe { x86_esc::write_quoted_avx512::<COLON>(out, bytes) };
        return;
    }
    #[cfg(all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ))]
    if MODE == MODE_AVX2 && bytes.len() >= 16 {
        unsafe { x86_esc::write_quoted_avx2::<COLON>(out, bytes) };
        return;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if MODE == MODE_NEON && bytes.len() >= 16 {
        unsafe { write_quoted_neon::<COLON>(out, bytes) };
        return;
    }
    write_quoted_generic::<COLON, MODE>(out, bytes);
}
#[cfg(feature = "dom")]
#[inline(always)]
unsafe fn serialize_value_impl<const PRETTY: bool, const MODE: u8>(
    out: &mut RawBuf<'_>,
    v: Value,
    arena: &Arena,
    strings: &[String],
    indent: usize,
) {
    match v {
        Value::Null => out.write_bytes_short(b"null"),
        Value::Bool(b) => out.write_bytes_short(if b { b"true" } else { b"false" }),
        Value::I64(i) => out.write_i64_raw(i),
        Value::U64(u) => out.write_u64_raw(u),
        Value::F64(f) => out.write_f64_raw(f),
        Value::String(idx) => unsafe { write_quoted_mode::<false, MODE>(out, &strings[idx]) },
        Value::Array(idx) => {
            let items = arena.get_array(idx);
            if items.is_empty() {
                out.write_bytes_short(b"[]");
                return;
            }
            out.write_byte(b'[');
            let mut i = 0usize;
            if !PRETTY && items[0].is_number() {
                out.ensure((items.len().min(64) * 21).saturating_add(96));
                let (mut p, mut out_end) = (out.ptr, out.end);
                while i + 1 < items.len() {
                    let (Value::F64(f0), Value::F64(f1)) = (items[i], items[i + 1]) else {
                        break;
                    };
                    if (out_end as usize).wrapping_sub(p as usize) < 2 * F64_BUF_SLACK + 8 {
                        out.ptr = p;
                        out.ensure(((items.len() - i).min(64) * 21).saturating_add(96));
                        (p, out_end) = (out.ptr, out.end);
                    }
                    if i > 0 {
                        unsafe {
                            *p = b',';
                            p = p.add(1);
                        }
                    }
                    p = unsafe { write_f64_pair_ptr(p, f0, f1) };
                    i += 2;
                }
                while i < items.len() {
                    let (out_end_need, f_val, i_val, u_val, tag) = match items[i] {
                        Value::F64(f) => (true, f, 0, 0, 0u8),
                        Value::I64(v) => (true, 0.0, v, 0, 1u8),
                        Value::U64(v) => (true, 0.0, 0, v, 2u8),
                        _ => (false, 0.0, 0, 0, 3u8),
                    };
                    if !out_end_need {
                        break;
                    }
                    if (out_end as usize).wrapping_sub(p as usize) < F64_BUF_SLACK + 8 {
                        out.ptr = p;
                        out.ensure(((items.len() - i).min(64) * 21).saturating_add(48));
                        (p, out_end) = (out.ptr, out.end);
                    }
                    if i > 0 {
                        unsafe {
                            *p = b',';
                            p = p.add(1);
                        }
                    }
                    p = unsafe {
                        match tag {
                            0 => write_f64_raw(p, f_val),
                            1 => write_i64_ptr(p, i_val),
                            _ => write_u64_ptr(p, u_val),
                        }
                    };
                    i += 1;
                }
                if i == items.len() {
                    unsafe { *p = b']' };
                    out.ptr = unsafe { p.add(1) };
                    return;
                }
                out.ptr = p;
            }
            while i < items.len() {
                if PRETTY {
                    write_comma_nl_indent(out, i > 0, indent + 1);
                } else if i > 0 {
                    out.write_byte(b',');
                }
                unsafe {
                    serialize_value_impl::<PRETTY, MODE>(
                        out,
                        items[i],
                        arena,
                        strings,
                        indent + usize::from(PRETTY),
                    )
                };
                i += 1;
            }
            if PRETTY {
                write_comma_nl_indent(out, false, indent);
            }
            out.write_byte(b']');
        }
        Value::Object(idx) => {
            let (ks, vs) = arena.object_entries(idx);
            if ks.is_empty() {
                out.write_bytes_short(b"{}");
                return;
            }
            out.write_byte(b'{');
            for (i, (&k_idx, &val)) in ks.iter().zip(vs.iter()).enumerate() {
                if PRETTY {
                    write_comma_nl_indent(out, i > 0, indent + 1);
                } else if i > 0 {
                    out.write_byte(b',');
                }
                unsafe { write_quoted_mode::<true, MODE>(out, &strings[k_idx as usize]) };
                if PRETTY {
                    out.write_byte(b' ');
                }
                unsafe {
                    serialize_value_impl::<PRETTY, MODE>(
                        out,
                        val,
                        arena,
                        strings,
                        indent + usize::from(PRETTY),
                    )
                };
            }
            if PRETTY {
                write_comma_nl_indent(out, false, indent);
            }
            out.write_byte(b'}');
        }
    }
}
macro_rules! dispatch_ser {
    ($out:expr, $est:expr, ($($arg:ident : $ty:ty),+), |$raw:ident, $m:ident| $call:expr) => {{
        let mut $raw = RawBuf::new($out, $est);
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        if detect::avx512bw() && detect::avx512dq_vl() && detect::bmi2_popcnt() && detect::avx2() {
            #[target_feature(enable = "avx512f,avx512bw,avx512vl,bmi1,bmi2,lzcnt,popcnt,avx2")]
            unsafe fn run_512<const P: bool>($raw: &mut RawBuf<'_>, $($arg: $ty),+) { const $m: u8 = MODE_AVX512; unsafe { $call }; }
            unsafe { run_512::<PRETTY>(&mut $raw, $($arg),+) };
            $raw.finish();
            return;
        }
        #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), target_feature = "sse2"))]
        if detect::avx2() && detect::bmi2_popcnt() {
            #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
            unsafe fn run_avx2<const P: bool>($raw: &mut RawBuf<'_>, $($arg: $ty),+) { const $m: u8 = MODE_AVX2; unsafe { $call }; }
            unsafe { run_avx2::<PRETTY>(&mut $raw, $($arg),+) };
            $raw.finish();
            return;
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            unsafe fn run_neon<const P: bool>($raw: &mut RawBuf<'_>, $($arg: $ty),+) { const $m: u8 = MODE_NEON; unsafe { $call }; }
            unsafe { run_neon::<PRETTY>(&mut $raw, $($arg),+) };
            $raw.finish();
            return;
        }
        #[allow(unreachable_code)]
        {
            unsafe fn run_gen<const P: bool>($raw: &mut RawBuf<'_>, $($arg: $ty),+) { const $m: u8 = MODE_GENERIC; unsafe { $call }; }
            unsafe { run_gen::<PRETTY>(&mut $raw, $($arg),+) };
            $raw.finish();
        }
    }};
}
#[cfg(feature = "dom")]
pub(crate) fn serialize_arena_into<const PRETTY: bool>(v: Value, arena: &Arena, out: &mut Vec<u8>) {
    let hint = arena.size_hint();
    let est = if PRETTY { hint.saturating_mul(2) } else { hint }.max(64);
    let strings = arena.strings();
    dispatch_ser!(out, est, (v: Value, arena: &Arena, strings: &[String]), |raw, M| serialize_value_impl::<P, M>(raw, v, arena, strings, 0));
}
#[cfg(feature = "dom")]
#[inline]
pub(crate) fn serialize_arena_into_indented<const PRETTY: bool>(
    v: Value,
    arena: &Arena,
    indent: usize,
    out: &mut Vec<u8>,
) {
    let strings = arena.strings();
    dispatch_ser!(out, 64, (v: Value, arena: &Arena, strings: &[String], indent: usize), |raw, M| serialize_value_impl::<P, M>(raw, v, arena, strings, indent));
}
#[cfg(all(feature = "dom", feature = "std"))]
#[inline(always)]
unsafe fn serialize_arena_array_to_writer_mode<
    const PRETTY: bool,
    const MODE: u8,
    W: std::io::Write,
>(
    items: &[Value],
    arena: &Arena,
    strings: &[String],
    buf: &mut Vec<u8>,
    w: &mut W,
) -> std::io::Result<()> {
    let mut raw = RawBuf::with_slack(buf, 64 * 1024);
    raw.write_byte(b'[');
    for (i, &item) in items.iter().enumerate() {
        if PRETTY {
            write_comma_nl_indent(&mut raw, i > 0, 1);
        } else if i > 0 {
            raw.write_byte(b',');
        }
        unsafe {
            serialize_value_impl::<PRETTY, MODE>(
                &mut raw,
                item,
                arena,
                strings,
                usize::from(PRETTY),
            )
        };
        let cur_len = (raw.ptr as usize) - (raw.vec.as_ptr() as usize);
        if cur_len >= 64 * 1024 {
            raw.finish();
            w.write_all(buf)?;
            buf.clear();
            raw = RawBuf::with_slack(buf, 64 * 1024);
        }
    }
    raw.write_bytes_short(if PRETTY { b"\n]" } else { b"]" });
    raw.finish();
    w.write_all(buf)
}

#[cfg(all(feature = "dom", feature = "std"))]
pub(crate) fn serialize_arena_to_writer<const PRETTY: bool, W: std::io::Write>(
    v: Value,
    arena: &Arena,
    mut w: W,
) -> std::io::Result<()> {
    let mut buf = Vec::with_capacity(64 * 1024 + 4096);
    match v {
        Value::Array(idx) => {
            let items = arena.get_array(idx);
            if items.is_empty() {
                return w.write_all(b"[]");
            }
            let strings = arena.strings();
            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            if detect::avx512bw()
                && detect::avx512dq_vl()
                && detect::bmi2_popcnt()
                && detect::avx2()
            {
                #[target_feature(enable = "avx512f,avx512bw,avx512vl,bmi1,bmi2,lzcnt,popcnt,avx2")]
                unsafe fn run_512<const P: bool, W: std::io::Write>(
                    items: &[Value],
                    arena: &Arena,
                    strings: &[String],
                    buf: &mut Vec<u8>,
                    w: &mut W,
                ) -> std::io::Result<()> {
                    unsafe {
                        serialize_arena_array_to_writer_mode::<P, MODE_AVX512, W>(
                            items, arena, strings, buf, w,
                        )
                    }
                }
                return unsafe { run_512::<PRETTY, W>(items, arena, strings, &mut buf, &mut w) };
            }
            #[cfg(all(
                any(target_arch = "x86_64", target_arch = "x86"),
                target_feature = "sse2"
            ))]
            if detect::avx2() && detect::bmi2_popcnt() {
                #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
                unsafe fn run_avx2<const P: bool, W: std::io::Write>(
                    items: &[Value],
                    arena: &Arena,
                    strings: &[String],
                    buf: &mut Vec<u8>,
                    w: &mut W,
                ) -> std::io::Result<()> {
                    unsafe {
                        serialize_arena_array_to_writer_mode::<P, MODE_AVX2, W>(
                            items, arena, strings, buf, w,
                        )
                    }
                }
                return unsafe { run_avx2::<PRETTY, W>(items, arena, strings, &mut buf, &mut w) };
            }
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            {
                return unsafe {
                    serialize_arena_array_to_writer_mode::<PRETTY, MODE_NEON, W>(
                        items, arena, strings, &mut buf, &mut w,
                    )
                };
            }
            #[allow(unreachable_code)]
            unsafe {
                serialize_arena_array_to_writer_mode::<PRETTY, MODE_GENERIC, W>(
                    items, arena, strings, &mut buf, &mut w,
                )
            }
        }
        _ => {
            serialize_arena_into::<PRETTY>(v, arena, &mut buf);
            w.write_all(&buf)
        }
    }
}
#[inline(always)]
unsafe fn serialize_flat_impl<const MODE: u8>(
    out: &mut RawBuf<'_>,
    v: FlatValue,
    arena: &FlatArena,
) {
    match v {
        FlatValue::Null => out.write_bytes_short(b"null"),
        FlatValue::Bool(b) => out.write_bytes_short(if b { b"true" } else { b"false" }),
        FlatValue::I64(i) => out.write_i64_raw(i),
        FlatValue::U64(u) => out.write_u64_raw(u),
        FlatValue::F64(f) => {
            out.ensure(F64_BUF_SLACK);
            out.ptr = unsafe { write_f64_bits_raw(out.ptr, f.to_bits()) };
        }
        FlatValue::String(idx) => unsafe {
            write_quoted_mode::<false, MODE>(out, arena.get_string(idx))
        },
        FlatValue::Array(idx) => {
            let items = arena.get_array(idx);
            if items.is_empty() {
                out.write_bytes_short(b"[]");
                return;
            }
            out.write_byte(b'[');
            let mut i = 0usize;
            if matches!(
                items[0],
                FlatValue::F64(_) | FlatValue::I64(_) | FlatValue::U64(_)
            ) {
                out.ensure((items.len().min(64) * 21).saturating_add(96));
                let (mut p, mut out_end) = (out.ptr, out.end);
                while i + 1 < items.len() {
                    let (FlatValue::F64(f0), FlatValue::F64(f1)) = (items[i], items[i + 1]) else {
                        break;
                    };
                    if (out_end as usize).wrapping_sub(p as usize) < 2 * F64_BUF_SLACK + 8 {
                        out.ptr = p;
                        out.ensure(((items.len() - i).min(64) * 21).saturating_add(96));
                        (p, out_end) = (out.ptr, out.end);
                    }
                    if i > 0 {
                        unsafe {
                            *p = b',';
                            p = p.add(1);
                        }
                    }
                    p = unsafe { write_f64_pair_ptr(p, f0, f1) };
                    i += 2;
                }
                while i < items.len() {
                    let (ok, f_val, i_val, u_val, tag) = match items[i] {
                        FlatValue::F64(f) => (true, f, 0, 0, 0u8),
                        FlatValue::I64(v) => (true, 0.0, v, 0, 1u8),
                        FlatValue::U64(v) => (true, 0.0, 0, v, 2u8),
                        _ => (false, 0.0, 0, 0, 3u8),
                    };
                    if !ok {
                        break;
                    }
                    if (out_end as usize).wrapping_sub(p as usize) < F64_BUF_SLACK + 8 {
                        out.ptr = p;
                        out.ensure(((items.len() - i).min(64) * 21).saturating_add(48));
                        (p, out_end) = (out.ptr, out.end);
                    }
                    if i > 0 {
                        unsafe {
                            *p = b',';
                            p = p.add(1);
                        }
                    }
                    p = unsafe {
                        match tag {
                            0 => write_f64_raw(p, f_val),
                            1 => write_i64_ptr(p, i_val),
                            _ => write_u64_ptr(p, u_val),
                        }
                    };
                    i += 1;
                }
                if i == items.len() {
                    unsafe { *p = b']' };
                    out.ptr = unsafe { p.add(1) };
                    return;
                }
                out.ptr = p;
            }
            while i < items.len() {
                if i > 0 {
                    out.write_byte(b',');
                }
                unsafe { serialize_flat_impl::<MODE>(out, items[i], arena) };
                i += 1;
            }
            out.write_byte(b']');
        }
        FlatValue::Object(idx) => {
            let (ks, vs) = arena.object_entries(idx);
            if ks.is_empty() {
                out.write_bytes_short(b"{}");
                return;
            }
            out.write_byte(b'{');
            for (i, (&k_idx, &val)) in ks.iter().zip(vs.iter()).enumerate() {
                if i > 0 {
                    out.write_byte(b',');
                }
                unsafe { write_quoted_mode::<true, MODE>(out, arena.get_string(k_idx)) };
                unsafe { serialize_flat_impl::<MODE>(out, val, arena) };
            }
            out.write_byte(b'}');
        }
    }
}
pub(crate) fn serialize_flat_into(v: FlatValue, arena: &FlatArena, out: &mut Vec<u8>) {
    let est = (arena.string_bytes_len() * 2).max(64);
    const PRETTY: bool = false;
    dispatch_ser!(out, est, (v: FlatValue, arena: &FlatArena), |raw, M| serialize_flat_impl::<M>(raw, v, arena));
}
pub(crate) fn serialize_flat_array_chunk_into(
    items: &[FlatValue],
    arena: &FlatArena,
    is_first_chunk: bool,
    is_last_chunk: bool,
    out: &mut Vec<u8>,
) {
    let est = (items.len() * 16).max(64);
    const PRETTY: bool = false;
    dispatch_ser!(
        out,
        est,
        (items: &[FlatValue], arena: &FlatArena, is_first_chunk: bool, is_last_chunk: bool),
        |raw, M| {
            for (j, &it) in items.iter().enumerate() {
                raw.write_byte(if is_first_chunk && j == 0 { b'[' } else { b',' });
                serialize_flat_impl::<M>(raw, it, arena);
            }
            if is_last_chunk {
                raw.write_byte(b']');
            }
        }
    );
}
pub(crate) fn serialize_flat_object_chunk_into(
    ks: &[u32],
    vs: &[FlatValue],
    arena: &FlatArena,
    is_first_chunk: bool,
    is_last_chunk: bool,
    out: &mut Vec<u8>,
) {
    let est = (ks.len() * 24).max(64);
    const PRETTY: bool = false;
    dispatch_ser!(
        out,
        est,
        (ks: &[u32], vs: &[FlatValue], arena: &FlatArena, is_first_chunk: bool, is_last_chunk: bool),
        |raw, M| {
            for j in 0..ks.len() {
                raw.write_byte(if is_first_chunk && j == 0 { b'{' } else { b',' });
                write_quoted_mode::<true, M>(raw, arena.get_string(ks[j]));
                serialize_flat_impl::<M>(raw, vs[j], arena);
            }
            if is_last_chunk {
                raw.write_byte(b'}');
            }
        }
    );
}
pub(crate) fn serialize_tape_chunk_into(
    tape: &Tape<'_>,
    items: &[(usize, usize)],
    is_object: bool,
    is_first_chunk: bool,
    is_last_chunk: bool,
    out: &mut Vec<u8>,
) {
    let est = (items.len() * 24).max(64);
    let flags =
        u8::from(is_object) | (u8::from(is_first_chunk) << 1) | (u8::from(is_last_chunk) << 2);
    const PRETTY: bool = false;
    dispatch_ser!(
        out,
        est,
        (tape: &Tape<'_>, items: &[(usize, usize)], flags: u8),
        |raw, M| {
            let (words, input_bytes, string_buf) =
                (&tape.words, tape.input.as_bytes(), &tape.string_buf);
            let is_object = (flags & 1) != 0;
            let is_first_chunk = (flags & 2) != 0;
            let is_last_chunk = (flags & 4) != 0;
            for (j, &(k_or_v, vi)) in items.iter().enumerate() {
                raw.write_byte(if is_first_chunk && j == 0 {
                    if is_object { b'{' } else { b'[' }
                } else {
                    b','
                });
                if is_object {
                    let _ =
                        write_tape_str_word::<true, M>(raw, words, k_or_v, input_bytes, string_buf);
                    let _ = serialize_tape_node::<M>(raw, words, vi, input_bytes, string_buf);
                } else {
                    let _ = serialize_tape_node::<M>(raw, words, k_or_v, input_bytes, string_buf);
                }
            }
            if is_last_chunk {
                raw.write_byte(if is_object { b'}' } else { b']' });
            }
        }
    );
}
#[inline(always)]
unsafe fn write_tape_str_word<const COLON: bool, const MODE: u8>(
    out: &mut RawBuf<'_>,
    words: &[u64],
    idx: usize,
    input_bytes: &[u8],
    string_buf: &[u8],
) -> usize {
    unsafe {
        let (w, tag) = (*words.get_unchecked(idx), *words.get_unchecked(idx) >> 60);
        let is_long = tag >= TAG_STR_BORROWED_LONG;
        let (s, len) = if is_long {
            let w2 = *words.get_unchecked(idx + 1);
            ((w2 as u32) as usize, (w2 >> 32) as usize)
        } else {
            ((w as u32) as usize, ((w >> 32) & LEN28_MASK) as usize)
        };
        if tag == TAG_STR_BORROWED || tag == TAG_STR_BORROWED_LONG {
            out.write_quoted_borrowed::<COLON>(input_bytes, s, len);
        } else {
            write_quoted_mode::<COLON, MODE>(
                out,
                core::str::from_utf8_unchecked(string_buf.get_unchecked(s..s + len)),
            );
        }
        idx + 1 + usize::from(is_long)
    }
}
#[inline(always)]
unsafe fn serialize_tape_node<const MODE: u8>(
    out: &mut RawBuf<'_>,
    words: &[u64],
    idx: usize,
    input_bytes: &[u8],
    string_buf: &[u8],
) -> usize {
    unsafe {
        let w = *words.get_unchecked(idx);
        match w >> 60 {
            TAG_NULL => {
                out.write_bytes_short(b"null");
                idx + 1
            }
            TAG_FALSE => {
                out.write_bytes_short(b"false");
                idx + 1
            }
            TAG_TRUE => {
                out.write_bytes_short(b"true");
                idx + 1
            }
            TAG_I64_INLINE => {
                out.write_i64_raw(((w as i64) << 4) >> 4);
                idx + 1
            }
            TAG_I64_EXT => {
                out.write_i64_raw(*words.get_unchecked(idx + 1) as i64);
                idx + 2
            }
            TAG_U64_EXT => {
                out.write_u64_raw(*words.get_unchecked(idx + 1));
                idx + 2
            }
            TAG_F64 => {
                out.ensure(F64_BUF_SLACK);
                out.ptr = write_f64_bits_raw(out.ptr, *words.get_unchecked(idx + 1));
                idx + 2
            }
            TAG_STR_BORROWED | TAG_STR_OWNED | TAG_STR_BORROWED_LONG | TAG_STR_OWNED_LONG => {
                write_tape_str_word::<false, MODE>(out, words, idx, input_bytes, string_buf)
            }
            TAG_ARRAY => {
                let (end, mut cur) = ((w as u32) as usize, idx + 1);
                if cur >= end {
                    out.write_bytes_short(b"[]");
                    return end;
                }
                out.write_byte(b'[');
                let first_tag = *words.get_unchecked(cur) >> 60;
                let mut need_comma = if matches!(
                    first_tag,
                    TAG_F64 | TAG_I64_INLINE | TAG_I64_EXT | TAG_U64_EXT
                ) {
                    out.ensure(((end - cur).min(64) * 21).saturating_add(96));
                    let (mut p, mut out_end, mut first) = (out.ptr, out.end, true);
                    while cur + 4 <= end
                        && (*words.get_unchecked(cur) >> 60) == TAG_F64
                        && (*words.get_unchecked(cur + 2) >> 60) == TAG_F64
                    {
                        if (out_end as usize).wrapping_sub(p as usize) < 2 * F64_BUF_SLACK + 8 {
                            out.ptr = p;
                            out.ensure(((end - cur).min(64) * 21).saturating_add(96));
                            (p, out_end) = (out.ptr, out.end);
                        }
                        if !first {
                            *p = b',';
                            p = p.add(1);
                        }
                        first = false;
                        p = write_f64_pair_ptr(
                            p,
                            f64::from_bits(*words.get_unchecked(cur + 1)),
                            f64::from_bits(*words.get_unchecked(cur + 3)),
                        );
                        cur += 4;
                    }
                    while cur < end {
                        let ew = *words.get_unchecked(cur);
                        let tag = ew >> 60;
                        if !matches!(tag, TAG_F64 | TAG_I64_INLINE | TAG_I64_EXT | TAG_U64_EXT) {
                            break;
                        }
                        if (out_end as usize).wrapping_sub(p as usize) < F64_BUF_SLACK + 8 {
                            out.ptr = p;
                            out.ensure(((end - cur).min(64) * 21).saturating_add(48));
                            (p, out_end) = (out.ptr, out.end);
                        }
                        if !first {
                            *p = b',';
                            p = p.add(1);
                        }
                        first = false;
                        p = match tag {
                            TAG_F64 => {
                                let bits = *words.get_unchecked(cur + 1);
                                cur += 2;
                                write_f64_bits_raw(p, bits)
                            }
                            TAG_I64_INLINE => {
                                cur += 1;
                                write_i64_ptr(p, ((ew as i64) << 4) >> 4)
                            }
                            TAG_I64_EXT => {
                                let v = *words.get_unchecked(cur + 1) as i64;
                                cur += 2;
                                write_i64_ptr(p, v)
                            }
                            _ => {
                                let v = *words.get_unchecked(cur + 1);
                                cur += 2;
                                write_u64_ptr(p, v)
                            }
                        };
                    }
                    if cur == end {
                        *p = b']';
                        out.ptr = p.add(1);
                        return end;
                    }
                    out.ptr = p;
                    true
                } else {
                    false
                };
                while cur < end {
                    if need_comma {
                        out.write_byte(b',');
                    }
                    need_comma = true;
                    cur = serialize_tape_node::<MODE>(out, words, cur, input_bytes, string_buf);
                }
                out.write_byte(b']');
                end
            }
            _ => {
                let (end, mut cur) = ((w as u32) as usize, idx + 1);
                if cur >= end {
                    out.write_bytes_short(b"{}");
                    return end;
                }
                out.write_byte(b'{');
                let mut first = true;
                while cur < end {
                    if !first {
                        out.write_byte(b',');
                    }
                    first = false;
                    cur =
                        write_tape_str_word::<true, MODE>(out, words, cur, input_bytes, string_buf);
                    cur = serialize_tape_node::<MODE>(out, words, cur, input_bytes, string_buf);
                }
                out.write_byte(b'}');
                end
            }
        }
    }
}
fn tape_est(tape: &Tape<'_>, start_idx: usize) -> usize {
    let words = &tape.words;
    if start_idx == 0 {
        tape.input.len().saturating_add(16).max(64)
    } else if (words[start_idx] >> 61) == 3 {
        (words[start_idx] as u32 as usize)
            .saturating_sub(start_idx)
            .saturating_mul(8)
            .max(64)
    } else {
        64
    }
}
pub(crate) fn serialize_tape_into(tape: &Tape<'_>, start_idx: usize, out: &mut Vec<u8>) {
    let words = &tape.words;
    if start_idx >= words.len() {
        return;
    }
    serialize_tape_est_into(tape, start_idx, tape_est(tape, start_idx), out);
}
fn serialize_tape_est_into(tape: &Tape<'_>, start_idx: usize, est: usize, out: &mut Vec<u8>) {
    let (words, input_bytes, string_buf) = (&tape.words, tape.input.as_bytes(), &tape.string_buf);
    const PRETTY: bool = false;
    dispatch_ser!(
        out, est, (words: &[u64], start_idx: usize, input_bytes: &[u8], string_buf: &[u8]),
        |raw, M| { let _ = serialize_tape_node::<M>(raw, words, start_idx, input_bytes, string_buf); }
    );
}
pub(crate) fn serialize_tape_string(tape: &Tape<'_>, start_idx: usize) -> String {
    if start_idx >= tape.words.len() {
        return String::new();
    }
    let est = tape_est(tape, start_idx);
    let mut out = Vec::with_capacity(est.saturating_add(128));
    serialize_tape_est_into(tape, start_idx, est, &mut out);
    unsafe { String::from_utf8_unchecked(out) }
}
#[inline]
pub(crate) fn select_escape_mode() -> u8 {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if detect::avx512bw() && detect::avx512dq_vl() && detect::bmi2_popcnt() && detect::avx2() {
        return MODE_AVX512;
    }
    #[cfg(all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ))]
    if detect::avx2() && detect::bmi2_popcnt() {
        return MODE_AVX2;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        return MODE_NEON;
    }
    #[allow(unreachable_code)]
    MODE_GENERIC
}
#[inline]
pub(crate) fn push_quoted_vec<const COLON: bool>(
    out: &mut Vec<u8>,
    mode: u8,
    s: &str,
    trailing_space: bool,
) {
    let _ = mode;
    let mut raw = RawBuf::with_slack(out, s.len().saturating_add(72));
    // Short strings (< 16 B) skip AVX2/AVX-512 dispatch entirely to avoid per-key `vzeroupper`.
    if s.len() < 16 {
        unsafe { write_quoted_mode::<COLON, MODE_GENERIC>(&mut raw, s) };
        if trailing_space {
            raw.write_byte(b' ');
        }
        raw.finish();
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if mode == MODE_AVX512 {
        #[target_feature(enable = "avx512f,avx512bw,avx512vl,bmi1,bmi2,lzcnt,popcnt,avx2")]
        unsafe fn call_512<const C: bool>(r: &mut RawBuf<'_>, s: &str) {
            unsafe { write_quoted_mode::<C, MODE_AVX512>(r, s) };
        }
        unsafe { call_512::<COLON>(&mut raw, s) };
        if trailing_space {
            raw.write_byte(b' ');
        }
        raw.finish();
        return;
    }
    #[cfg(all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ))]
    if mode == MODE_AVX2 {
        #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
        unsafe fn call_avx2<const C: bool>(r: &mut RawBuf<'_>, s: &str) {
            unsafe { write_quoted_mode::<C, MODE_AVX2>(r, s) };
        }
        unsafe { call_avx2::<COLON>(&mut raw, s) };
        if trailing_space {
            raw.write_byte(b' ');
        }
        raw.finish();
        return;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if mode == MODE_NEON {
        unsafe { write_quoted_mode::<COLON, MODE_NEON>(&mut raw, s) };
        if trailing_space {
            raw.write_byte(b' ');
        }
        raw.finish();
        return;
    }
    unsafe { write_quoted_mode::<COLON, MODE_GENERIC>(&mut raw, s) };
    if trailing_space {
        raw.write_byte(b' ');
    }
    raw.finish();
}
#[inline(always)]
pub(crate) fn push_u64_vec(out: &mut Vec<u8>, v: u64) {
    let len = out.len();
    if out.capacity() - len < 24 {
        crate::bpath_prim::vec_reserve_cold(out, 128);
    }
    unsafe {
        let base = out.as_mut_ptr();
        let end = write_u64_ptr(base.add(len), v);
        out.set_len((end as usize) - (base as usize));
    }
}
#[inline(always)]
pub(crate) fn push_i64_vec(out: &mut Vec<u8>, v: i64) {
    let len = out.len();
    if out.capacity() - len < 24 {
        crate::bpath_prim::vec_reserve_cold(out, 128);
    }
    unsafe {
        let base = out.as_mut_ptr();
        let end = write_i64_ptr(base.add(len), v);
        out.set_len((end as usize) - (base as usize));
    }
}
#[inline(always)]
pub(crate) fn push_f64_vec(out: &mut Vec<u8>, v: f64) {
    let len = out.len();
    if out.capacity() - len < F64_BUF_SLACK {
        crate::bpath_prim::vec_reserve_cold(out, 128);
    }
    unsafe {
        let base = out.as_mut_ptr();
        let end = write_f64_raw(base.add(len), v);
        out.set_len((end as usize) - (base as usize));
    }
}
#[inline]
pub(crate) fn push_nl_indent_vec(out: &mut Vec<u8>, need_comma: bool, spaces: usize) {
    const SPACES32: [u8; 32] = [b' '; 32];
    let need = spaces.max(32) + 4;
    let len = out.len();
    if out.capacity() - len < need {
        crate::bpath_prim::vec_reserve_cold(out, need.saturating_add(128));
    }
    unsafe {
        let base = out.as_mut_ptr();
        let mut p = base.add(len);
        if need_comma {
            *p = b',';
            p = p.add(1);
        }
        *p = b'\n';
        let dst = p.add(1);
        if spaces <= 32 {
            core::ptr::copy_nonoverlapping(SPACES32.as_ptr(), dst, 32);
        } else {
            core::ptr::write_bytes(dst, b' ', spaces);
        }
        out.set_len((dst.add(spaces) as usize) - (base as usize));
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use alloc::format;
    fn push_int_bytes(out: &mut Vec<u8>, neg: bool, abs: u64) {
        let mut r = RawBuf::new(out, 24);
        if neg {
            r.write_byte(b'-');
        }
        r.write_u64_raw(abs);
        r.finish();
    }
    fn push_f64_bytes(out: &mut Vec<u8>, v: f64) {
        let mut r = RawBuf::new(out, F64_BUF_SLACK);
        r.write_f64_raw(v);
        r.finish();
    }
    #[test]
    fn find_next_escape_agrees_across_swar_simd_and_all_256_bytes() {
        for byte in 0..=255u8 {
            let want = needs_escape_byte(byte);
            for lane in 0..8usize {
                let mut w = *b"aaaaaaaa";
                w[lane] = byte;
                assert_eq!(find_next_escape_swar(&w), want.then_some(lane));
            }
        }
        for len in [0, 1, 7, 8, 15, 31, 32, 33, 63, 64, 65, 131] {
            let mut buf = alloc::vec![b'x'; len];
            assert_eq!(find_next_escape(&buf), None);
            if len > 0 {
                for &(pos, byte) in &[(len - 1, 0x1F), (len / 2, b'"')] {
                    buf[pos] = byte;
                    assert_eq!(find_next_escape(&buf), Some(pos));
                    #[cfg(all(
                        any(target_arch = "x86_64", target_arch = "x86"),
                        target_feature = "sse2"
                    ))]
                    assert_eq!(unsafe { x86_esc::find_sse2(&buf) }, Some(pos));
                }
            }
        }
    }
    #[test]
    fn push_int_and_f64_bytes_match_std_debug() {
        let mut buf = Vec::new();
        for n in [0i64, 1, -1, 9, 10, -10, 99, 100, -999, i64::MIN, i64::MAX] {
            buf.clear();
            push_int_bytes(&mut buf, n < 0, n.unsigned_abs());
            assert_eq!(core::str::from_utf8(&buf).unwrap(), format!("{n}"));
        }
        const U64S: &[u64] = &[
            0,
            1,
            9,
            10,
            99,
            100,
            99_999_999,
            100_000_000,
            342_742_596,
            1_372_701_600_000,
            9_999_999_999_999_999,
            10_000_000_000_000_000,
            10_000_000_000_000_001,
            505_874_924_095_815_681,
            u64::MAX - 99_999_999,
            u64::MAX,
        ];
        for &u in U64S {
            buf.clear();
            push_int_bytes(&mut buf, false, u);
            assert_eq!(core::str::from_utf8(&buf).unwrap(), format!("{u}"));
        }
        const F64S: &[f64] = &[
            0.0,
            -0.0,
            1.0,
            -1.0,
            0.1,
            0.25,
            -2.5,
            3.75,
            0.0001,
            0.00001,
            123456.789,
            1e10,
            1e15,
            f64::MAX,
            f64::MIN,
            5e-324,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];
        for &v in F64S {
            buf.clear();
            push_f64_bytes(&mut buf, v);
            let want = if v.is_finite() {
                format!("{v:?}")
            } else {
                String::from("null")
            };
            assert_eq!(core::str::from_utf8(&buf).unwrap(), want, "v={v:?}");
        }
    }
    #[cfg(feature = "dom")]
    #[test]
    #[should_panic]
    fn serialize_value_out_of_bounds_string_index_panics_safely() {
        let mut a = Arena::new();
        a.set_root(Value::String(999_999));
        let mut out = Vec::new();
        serialize_arena_into::<false>(a.root(), &a, &mut out);
    }
    #[cfg(feature = "dom")]
    #[test]
    fn pretty_print_small_indent_respects_allocation_bounds() {
        let a = crate::parse(r#"{"a":1,"b":2}"#).unwrap();
        let mut out = Vec::with_capacity(8);
        serialize_arena_into::<true>(a.root(), &a, &mut out);
        assert_eq!(
            core::str::from_utf8(&out).unwrap(),
            "{\n  \"a\": 1,\n  \"b\": 2\n}"
        );
    }
}
