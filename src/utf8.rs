// SPDX-License-Identifier: AGPL-3.0-only

//! Runtime-dispatched SIMD UTF-8 validation (Keiser-Lemire 3-table lookup) across
//! `AVX-512BW`, `AVX2`, `NEON`, `WASM simd128`, and 64-bit SWAR ASCII fast-skip.
//!
//! Also provides internal `Avx512Utf8Checker`, `Avx2Utf8Checker`, `NeonUtf8Checker`,
//! and `WasmUtf8Checker` state machines so Stage 1 (`json_scan`) and `minify`
//! can fuse UTF-8 validation directly into their structural pass without touching
//! memory a second time.

use crate::parser::JsonParseError;

const TOO_SHORT: u8 = 1 << 0;
const TOO_LONG: u8 = 1 << 1;
const OVERLONG_3: u8 = 1 << 2;
const TOO_LARGE: u8 = 1 << 3;
const SURROGATE: u8 = 1 << 4;
const OVERLONG_2: u8 = 1 << 5;
const OVERLONG_4: u8 = 1 << 6;
const TOO_LARGE_1000: u8 = 1 << 6;
const TWO_CONTS: u8 = 1 << 7;
const CARRY: u8 = TOO_SHORT | TOO_LONG | TWO_CONTS;

#[allow(dead_code)]
pub(crate) const TBL_B1_HI: [u8; 16] = [
    TOO_LONG,
    TOO_LONG,
    TOO_LONG,
    TOO_LONG,
    TOO_LONG,
    TOO_LONG,
    TOO_LONG,
    TOO_LONG,
    TWO_CONTS,
    TWO_CONTS,
    TWO_CONTS,
    TWO_CONTS,
    TOO_SHORT | OVERLONG_2,
    TOO_SHORT,
    TOO_SHORT | OVERLONG_3 | SURROGATE,
    TOO_SHORT | TOO_LARGE | TOO_LARGE_1000,
];

#[allow(dead_code)]
pub(crate) const TBL_B1_LO: [u8; 16] = [
    CARRY | OVERLONG_3 | OVERLONG_2 | OVERLONG_4,
    CARRY | OVERLONG_2,
    CARRY,
    CARRY,
    CARRY | TOO_LARGE,
    CARRY | TOO_LARGE | TOO_LARGE_1000,
    CARRY | TOO_LARGE | TOO_LARGE_1000,
    CARRY | TOO_LARGE | TOO_LARGE_1000,
    CARRY | TOO_LARGE | TOO_LARGE_1000,
    CARRY | TOO_LARGE | TOO_LARGE_1000,
    CARRY | TOO_LARGE | TOO_LARGE_1000,
    CARRY | TOO_LARGE | TOO_LARGE_1000,
    CARRY | TOO_LARGE | TOO_LARGE_1000,
    CARRY | TOO_LARGE | TOO_LARGE_1000 | SURROGATE,
    CARRY | TOO_LARGE | TOO_LARGE_1000,
    CARRY | TOO_LARGE | TOO_LARGE_1000,
];

#[allow(dead_code)]
pub(crate) const TBL_B2_HI: [u8; 16] = [
    TOO_SHORT,
    TOO_SHORT,
    TOO_SHORT,
    TOO_SHORT,
    TOO_SHORT,
    TOO_SHORT,
    TOO_SHORT,
    TOO_SHORT,
    TOO_LONG | OVERLONG_2 | TWO_CONTS | OVERLONG_3 | OVERLONG_4,
    TOO_LONG | OVERLONG_2 | TWO_CONTS | OVERLONG_3 | TOO_LARGE,
    TOO_LONG | OVERLONG_2 | TWO_CONTS | SURROGATE | TOO_LARGE,
    TOO_LONG | OVERLONG_2 | TWO_CONTS | SURROGATE | TOO_LARGE,
    TOO_SHORT,
    TOO_SHORT,
    TOO_SHORT,
    TOO_SHORT,
];

#[allow(dead_code)]
const INCOMPLETE_16: [u8; 16] = [
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xEF, 0xDF, 0xBF,
];

#[allow(dead_code)]
const INCOMPLETE_32: [u8; 32] = [
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xEF, 0xDF, 0xBF,
];

#[allow(dead_code)]
const INCOMPLETE_64: [u8; 64] = [
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xEF, 0xDF, 0xBF,
];

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
pub(crate) mod x512 {
    use super::*;
    use crate::x86_arch::*;

    /// Streaming 64/128-byte AVX-512BW Keiser-Lemire UTF-8 state machine.
    pub(crate) struct Avx512Utf8Checker {
        prev: __m512i,
        err: __m512i,
        prev_inc_mask: u64,
        err_inc: u64,
        t_b1_hi: __m512i,
        t_b1_lo: __m512i,
        t_b2_hi: __m512i,
        inc_max: __m512i,
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    unsafe fn check_one_512(
        cur: __m512i,
        prev: __m512i,
        t_b1_hi: __m512i,
        t_b1_lo: __m512i,
        t_b2_hi: __m512i,
        mask_0f: __m512i,
        c_e0: __m512i,
        c_f0: __m512i,
        bit80: __m512i,
    ) -> __m512i {
        let prev128 = _mm512_alignr_epi32::<12>(cur, prev);
        let prev1 = _mm512_alignr_epi8::<15>(cur, prev128);
        let prev2 = _mm512_alignr_epi8::<14>(cur, prev128);
        let prev3 = _mm512_alignr_epi8::<13>(cur, prev128);

        let p1_hi = _mm512_and_si512(_mm512_srli_epi16::<4>(prev1), mask_0f);
        let p1_lo = _mm512_and_si512(prev1, mask_0f);
        let c_hi = _mm512_and_si512(_mm512_srli_epi16::<4>(cur), mask_0f);

        let b1_hi = _mm512_shuffle_epi8(t_b1_hi, p1_hi);
        let b1_lo = _mm512_shuffle_epi8(t_b1_lo, p1_lo);
        let b2_hi = _mm512_shuffle_epi8(t_b2_hi, c_hi);
        let sc = _mm512_ternarylogic_epi32::<0x80>(b1_hi, b1_lo, b2_hi);

        let m23 = _mm512_cmpge_epu8_mask(prev2, c_e0) | _mm512_cmpge_epu8_mask(prev3, c_f0);
        _mm512_mask_add_epi8(sc, m23, sc, bit80)
    }

    impl Avx512Utf8Checker {
        #[target_feature(enable = "avx512f,avx512bw")]
        #[inline]
        pub(crate) unsafe fn new() -> Self {
            unsafe {
                let z = _mm512_setzero_si512();
                Self {
                    prev: z,
                    err: z,
                    prev_inc_mask: 0,
                    err_inc: 0,
                    t_b1_hi: _mm512_broadcast_i32x4(_mm_loadu_si128(TBL_B1_HI.as_ptr() as _)),
                    t_b1_lo: _mm512_broadcast_i32x4(_mm_loadu_si128(TBL_B1_LO.as_ptr() as _)),
                    t_b2_hi: _mm512_broadcast_i32x4(_mm_loadu_si128(TBL_B2_HI.as_ptr() as _)),
                    inc_max: _mm512_loadu_si512(INCOMPLETE_64.as_ptr() as _),
                }
            }
        }

        #[target_feature(enable = "avx512f,avx512bw")]
        #[inline]
        pub(crate) unsafe fn feed_ascii(&mut self) {
            self.err_inc |= self.prev_inc_mask;
            self.prev_inc_mask = 0;
            self.prev = _mm512_setzero_si512();
        }

        #[target_feature(enable = "avx512f,avx512bw")]
        #[inline]
        pub(crate) unsafe fn feed_pair(&mut self, v0: __m512i, v1: __m512i) -> bool {
            if _mm512_movepi8_mask(_mm512_or_si512(v0, v1)) == 0 {
                unsafe { self.feed_ascii() };
                false
            } else {
                unsafe { self.check_pair(v0, v1) };
                true
            }
        }

        #[target_feature(enable = "avx512f,avx512bw")]
        #[inline]
        pub(crate) unsafe fn check_pair(&mut self, v0: __m512i, v1: __m512i) {
            let mask_0f = _mm512_set1_epi8(0x0F);
            let c_e0 = _mm512_set1_epi8(0xE0u8 as i8);
            let c_f0 = _mm512_set1_epi8(0xF0u8 as i8);
            let bit80 = _mm512_set1_epi8(TWO_CONTS as i8);
            let (e0, e1) = unsafe {
                (
                    check_one_512(
                        v0,
                        self.prev,
                        self.t_b1_hi,
                        self.t_b1_lo,
                        self.t_b2_hi,
                        mask_0f,
                        c_e0,
                        c_f0,
                        bit80,
                    ),
                    check_one_512(
                        v1,
                        v0,
                        self.t_b1_hi,
                        self.t_b1_lo,
                        self.t_b2_hi,
                        mask_0f,
                        c_e0,
                        c_f0,
                        bit80,
                    ),
                )
            };
            self.err = _mm512_ternarylogic_epi32::<0xFE>(self.err, e0, e1);
            self.prev = v1;
            self.prev_inc_mask = _mm512_cmpgt_epu8_mask(v1, self.inc_max);
        }

        #[target_feature(enable = "avx512f,avx512bw")]
        #[inline]
        pub(crate) unsafe fn check_block(&mut self, v: __m512i) {
            let mask_0f = _mm512_set1_epi8(0x0F);
            let c_e0 = _mm512_set1_epi8(0xE0u8 as i8);
            let c_f0 = _mm512_set1_epi8(0xF0u8 as i8);
            let bit80 = _mm512_set1_epi8(TWO_CONTS as i8);
            let e = unsafe {
                check_one_512(
                    v,
                    self.prev,
                    self.t_b1_hi,
                    self.t_b1_lo,
                    self.t_b2_hi,
                    mask_0f,
                    c_e0,
                    c_f0,
                    bit80,
                )
            };
            self.err = _mm512_or_si512(self.err, e);
            self.prev = v;
            self.prev_inc_mask = _mm512_cmpgt_epu8_mask(v, self.inc_max);
        }

        #[target_feature(enable = "avx512f,avx512bw")]
        #[inline]
        pub(crate) unsafe fn finish_ok(self) -> bool {
            self.err_inc == 0
                && self.prev_inc_mask == 0
                && _mm512_test_epi8_mask(self.err, self.err) == 0
        }
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    pub(super) unsafe fn validate_avx512(bytes: &[u8]) -> bool {
        unsafe {
            let mut ck = Avx512Utf8Checker::new();
            let (ptr, len) = (bytes.as_ptr(), bytes.len());
            let mut at = 0usize;
            while at + 128 <= len {
                let v0 = _mm512_loadu_si512(ptr.add(at) as _);
                let v1 = _mm512_loadu_si512(ptr.add(at + 64) as _);
                let _ = ck.feed_pair(v0, v1);
                at += 128;
            }
            if at + 64 <= len {
                let v = _mm512_loadu_si512(ptr.add(at) as _);
                if _mm512_movepi8_mask(v) == 0 {
                    ck.feed_ascii();
                } else {
                    ck.check_block(v);
                }
                at += 64;
            }
            if at < len {
                let rem = len - at;
                let vm = (1u64 << rem) - 1;
                let v = _mm512_maskz_loadu_epi8(vm, ptr.add(at) as _);
                if _mm512_movepi8_mask(v) == 0 {
                    ck.feed_ascii();
                } else {
                    ck.check_block(v);
                }
            }
            ck.finish_ok()
        }
    }
}

crate::x86_sse2! {
pub(crate) mod x2 {
    use super::*;
    use crate::x86_arch::*;

    /// Streaming 32-byte AVX2 Keiser-Lemire UTF-8 state machine.
    pub(crate) struct Avx2Utf8Checker {
        prev: __m256i,
        prev_incomplete: __m256i,
        err: __m256i,
        t_b1_hi: __m256i,
        t_b1_lo: __m256i,
        t_b2_hi: __m256i,
        inc_max: __m256i,
    }

    impl Avx2Utf8Checker {
        #[target_feature(enable = "avx2")]
        #[inline]
        pub(crate) unsafe fn new() -> Self {
            unsafe {
                let z = _mm256_setzero_si256();
                Self {
                    prev: z,
                    prev_incomplete: z,
                    err: z,
                    t_b1_hi: _mm256_broadcastsi128_si256(_mm_loadu_si128(TBL_B1_HI.as_ptr() as _)),
                    t_b1_lo: _mm256_broadcastsi128_si256(_mm_loadu_si128(TBL_B1_LO.as_ptr() as _)),
                    t_b2_hi: _mm256_broadcastsi128_si256(_mm_loadu_si128(TBL_B2_HI.as_ptr() as _)),
                    inc_max: _mm256_loadu_si256(INCOMPLETE_32.as_ptr() as _),
                }
            }
        }

        #[target_feature(enable = "avx2")]
        #[inline]
        pub(crate) unsafe fn feed_ascii(&mut self) {
            self.err = _mm256_or_si256(self.err, self.prev_incomplete);
            let z = _mm256_setzero_si256();
            self.prev = z;
            self.prev_incomplete = z;
        }

        #[target_feature(enable = "avx2")]
        #[inline]
        pub(crate) unsafe fn feed_pair(&mut self, v0: __m256i, v1: __m256i) -> bool {
            if _mm256_movemask_epi8(_mm256_or_si256(v0, v1)) == 0 {
                unsafe { self.feed_ascii() };
                false
            } else {
                unsafe {
                    self.check_block(v0);
                    self.check_block(v1);
                }
                true
            }
        }

        #[target_feature(enable = "avx2")]
        #[inline]
        pub(crate) unsafe fn check_block(&mut self, cur: __m256i) {
            let prev128 = _mm256_permute2x128_si256::<0x21>(self.prev, cur);
            let prev1 = _mm256_alignr_epi8::<15>(cur, prev128);
            let prev2 = _mm256_alignr_epi8::<14>(cur, prev128);
            let prev3 = _mm256_alignr_epi8::<13>(cur, prev128);

            let mask_0f = _mm256_set1_epi8(0x0F);
            let p1_hi = _mm256_and_si256(_mm256_srli_epi16::<4>(prev1), mask_0f);
            let p1_lo = _mm256_and_si256(prev1, mask_0f);
            let c_hi = _mm256_and_si256(_mm256_srli_epi16::<4>(cur), mask_0f);

            let b1_hi = _mm256_shuffle_epi8(self.t_b1_hi, p1_hi);
            let b1_lo = _mm256_shuffle_epi8(self.t_b1_lo, p1_lo);
            let b2_hi = _mm256_shuffle_epi8(self.t_b2_hi, c_hi);
            let sc = _mm256_and_si256(_mm256_and_si256(b1_hi, b1_lo), b2_hi);

            let is_3rd = _mm256_subs_epu8(prev2, _mm256_set1_epi8(0xDFu8 as i8));
            let is_4th = _mm256_subs_epu8(prev3, _mm256_set1_epi8(0xEFu8 as i8));
            // `must23` is in `0x00..=0x30`, so signed `cmpgt(must23, 0)` produces `0xFF` where > 0.
            let must23 = _mm256_or_si256(is_3rd, is_4th);
            let must23_80 = _mm256_and_si256(
                _mm256_cmpgt_epi8(must23, _mm256_setzero_si256()),
                _mm256_set1_epi8(TWO_CONTS as i8),
            );

            let block_err = _mm256_xor_si256(sc, must23_80);
            self.err = _mm256_or_si256(self.err, block_err);
            self.prev = cur;
            self.prev_incomplete = _mm256_subs_epu8(cur, self.inc_max);
        }

        #[target_feature(enable = "avx2")]
        #[inline]
        pub(crate) unsafe fn finish_ok(self) -> bool {
            let e = _mm256_or_si256(self.err, self.prev_incomplete);
            _mm256_testz_si256(e, e) != 0
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn validate_avx2(bytes: &[u8]) -> bool {
        unsafe {
            let mut ck = Avx2Utf8Checker::new();
            let (ptr, len) = (bytes.as_ptr(), bytes.len());
            let mut at = 0usize;
            while at + 64 <= len {
                let v0 = _mm256_loadu_si256(ptr.add(at) as _);
                let v1 = _mm256_loadu_si256(ptr.add(at + 32) as _);
                let _ = ck.feed_pair(v0, v1);
                at += 64;
            }
            if at + 32 <= len {
                let v = _mm256_loadu_si256(ptr.add(at) as _);
                if _mm256_movemask_epi8(v) == 0 {
                    ck.feed_ascii();
                } else {
                    ck.check_block(v);
                }
                at += 32;
            }
            if at < len {
                let mut tail = [0u8; 32];
                core::ptr::copy_nonoverlapping(ptr.add(at), tail.as_mut_ptr(), len - at);
                let v = _mm256_loadu_si256(tail.as_ptr() as _);
                if _mm256_movemask_epi8(v) == 0 {
                    ck.feed_ascii();
                } else {
                    ck.check_block(v);
                }
            }
            ck.finish_ok()
        }
    }
}
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
pub(crate) mod neon {
    use super::*;
    use core::arch::aarch64::*;

    /// Streaming 16/64-byte ARM64 NEON Keiser-Lemire UTF-8 state machine.
    pub(crate) struct NeonUtf8Checker {
        prev: uint8x16_t,
        prev_inc: uint8x16_t,
        err: uint8x16_t,
        t_b1_hi: uint8x16_t,
        t_b1_lo: uint8x16_t,
        t_b2_hi: uint8x16_t,
        inc_max: uint8x16_t,
    }

    impl NeonUtf8Checker {
        #[inline(always)]
        pub(crate) unsafe fn new() -> Self {
            unsafe {
                let z = vdupq_n_u8(0);
                Self {
                    prev: z,
                    prev_inc: z,
                    err: z,
                    t_b1_hi: vld1q_u8(TBL_B1_HI.as_ptr()),
                    t_b1_lo: vld1q_u8(TBL_B1_LO.as_ptr()),
                    t_b2_hi: vld1q_u8(TBL_B2_HI.as_ptr()),
                    inc_max: vld1q_u8(INCOMPLETE_16.as_ptr()),
                }
            }
        }

        #[inline(always)]
        pub(crate) unsafe fn feed_ascii(&mut self) {
            unsafe {
                let z = vdupq_n_u8(0);
                self.err = vorrq_u8(self.err, self.prev_inc);
                self.prev_inc = z;
                self.prev = z;
            }
        }

        #[inline(always)]
        pub(crate) unsafe fn check_block(&mut self, cur: uint8x16_t) {
            unsafe {
                step_neon(
                    cur,
                    &mut self.prev,
                    &mut self.prev_inc,
                    &mut self.err,
                    self.t_b1_hi,
                    self.t_b1_lo,
                    self.t_b2_hi,
                    self.inc_max,
                );
            }
        }

        #[inline(always)]
        pub(crate) unsafe fn feed_quad_ptr(&mut self, p: *const u8) -> bool {
            unsafe {
                let (v0, v1, v2, v3) = (
                    vld1q_u8(p),
                    vld1q_u8(p.add(16)),
                    vld1q_u8(p.add(32)),
                    vld1q_u8(p.add(48)),
                );
                let any = vorrq_u8(vorrq_u8(v0, v1), vorrq_u8(v2, v3));
                if vmaxvq_u8(any) < 0x80 {
                    self.feed_ascii();
                    false
                } else {
                    self.check_block(v0);
                    self.check_block(v1);
                    self.check_block(v2);
                    self.check_block(v3);
                    true
                }
            }
        }

        #[inline(always)]
        pub(crate) unsafe fn finish_ok(mut self) -> bool {
            unsafe {
                self.err = vorrq_u8(self.err, self.prev_inc);
                vmaxvq_u8(self.err) == 0
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    unsafe fn step_neon(
        cur: uint8x16_t,
        prev: &mut uint8x16_t,
        prev_inc: &mut uint8x16_t,
        err: &mut uint8x16_t,
        t_b1_hi: uint8x16_t,
        t_b1_lo: uint8x16_t,
        t_b2_hi: uint8x16_t,
        inc_max: uint8x16_t,
    ) {
        unsafe {
            let prev1 = vextq_u8::<15>(*prev, cur);
            let prev2 = vextq_u8::<14>(*prev, cur);
            let prev3 = vextq_u8::<13>(*prev, cur);
            let p1_hi = vshrq_n_u8::<4>(prev1);
            let p1_lo = vandq_u8(prev1, vdupq_n_u8(0x0F));
            let c_hi = vshrq_n_u8::<4>(cur);
            let sc = vandq_u8(
                vandq_u8(vqtbl1q_u8(t_b1_hi, p1_hi), vqtbl1q_u8(t_b1_lo, p1_lo)),
                vqtbl1q_u8(t_b2_hi, c_hi),
            );
            let must23 = vorrq_u8(
                vqsubq_u8(prev2, vdupq_n_u8(0xDF)),
                vqsubq_u8(prev3, vdupq_n_u8(0xEF)),
            );
            let must23_80 = vandq_u8(vcgtq_u8(must23, vdupq_n_u8(0)), vdupq_n_u8(TWO_CONTS));
            *err = vorrq_u8(*err, veorq_u8(sc, must23_80));
            *prev = cur;
            *prev_inc = vqsubq_u8(cur, inc_max);
        }
    }

    pub(super) unsafe fn validate_neon(bytes: &[u8]) -> bool {
        unsafe {
            let mut ck = NeonUtf8Checker::new();
            let (ptr, len) = (bytes.as_ptr(), bytes.len());
            let mut at = 0usize;
            while at + 64 <= len {
                let _ = ck.feed_quad_ptr(ptr.add(at));
                at += 64;
            }
            while at + 16 <= len {
                let cur = vld1q_u8(ptr.add(at));
                if vmaxvq_u8(cur) < 0x80 {
                    ck.feed_ascii();
                } else {
                    ck.check_block(cur);
                }
                at += 16;
            }
            if at < len {
                let mut tail = [0u8; 16];
                core::ptr::copy_nonoverlapping(ptr.add(at), tail.as_mut_ptr(), len - at);
                let cur = vld1q_u8(tail.as_ptr());
                if vmaxvq_u8(cur) < 0x80 {
                    ck.feed_ascii();
                } else {
                    ck.check_block(cur);
                }
            }
            ck.finish_ok()
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(crate) mod wasm {
    use super::*;
    use core::arch::wasm32::*;

    /// Streaming 16/64-byte WebAssembly `simd128` Keiser-Lemire UTF-8 state machine.
    pub(crate) struct WasmUtf8Checker {
        prev: v128,
        prev_inc: v128,
        err: v128,
        t_b1_hi: v128,
        t_b1_lo: v128,
        t_b2_hi: v128,
        inc_max: v128,
    }

    impl WasmUtf8Checker {
        #[inline(always)]
        pub(crate) unsafe fn new() -> Self {
            unsafe {
                let z = u8x16_splat(0);
                Self {
                    prev: z,
                    prev_inc: z,
                    err: z,
                    t_b1_hi: v128_load(TBL_B1_HI.as_ptr() as _),
                    t_b1_lo: v128_load(TBL_B1_LO.as_ptr() as _),
                    t_b2_hi: v128_load(TBL_B2_HI.as_ptr() as _),
                    inc_max: v128_load(INCOMPLETE_16.as_ptr() as _),
                }
            }
        }

        #[inline(always)]
        pub(crate) fn feed_ascii(&mut self) {
            let z = u8x16_splat(0);
            self.err = v128_or(self.err, self.prev_inc);
            self.prev_inc = z;
            self.prev = z;
        }

        #[inline(always)]
        pub(crate) fn check_block(&mut self, cur: v128) {
            let prev1 =
                i8x16_shuffle::<15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30>(
                    self.prev, cur,
                );
            let prev2 =
                i8x16_shuffle::<14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29>(
                    self.prev, cur,
                );
            let prev3 =
                i8x16_shuffle::<13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28>(
                    self.prev, cur,
                );

            let mask_0f = u8x16_splat(0x0F);
            let p1_hi = u8x16_shr(prev1, 4);
            let p1_lo = v128_and(prev1, mask_0f);
            let c_hi = u8x16_shr(cur, 4);

            let sc = v128_and(
                v128_and(
                    u8x16_swizzle(self.t_b1_hi, p1_hi),
                    u8x16_swizzle(self.t_b1_lo, p1_lo),
                ),
                u8x16_swizzle(self.t_b2_hi, c_hi),
            );
            let must23 = v128_or(
                u8x16_sub_sat(prev2, u8x16_splat(0xDF)),
                u8x16_sub_sat(prev3, u8x16_splat(0xEF)),
            );
            let must23_80 = v128_and(u8x16_gt(must23, u8x16_splat(0)), u8x16_splat(TWO_CONTS));
            self.err = v128_or(self.err, v128_xor(sc, must23_80));
            self.prev = cur;
            self.prev_inc = u8x16_sub_sat(cur, self.inc_max);
        }

        #[inline(always)]
        pub(crate) fn feed_quad(&mut self, v0: v128, v1: v128, v2: v128, v3: v128) -> bool {
            let any = v128_or(v128_or(v0, v1), v128_or(v2, v3));
            if u8x16_bitmask(any) == 0 {
                self.feed_ascii();
                false
            } else {
                self.check_block(v0);
                self.check_block(v1);
                self.check_block(v2);
                self.check_block(v3);
                true
            }
        }

        #[inline(always)]
        pub(crate) fn finish_ok(self) -> bool {
            !v128_any_true(v128_or(self.err, self.prev_inc))
        }
    }

    pub(super) unsafe fn validate_wasm(bytes: &[u8]) -> bool {
        unsafe {
            let mut ck = WasmUtf8Checker::new();
            let (ptr, len) = (bytes.as_ptr(), bytes.len());
            let mut at = 0usize;
            while at + 64 <= len {
                let (v0, v1, v2, v3) = (
                    v128_load(ptr.add(at) as _),
                    v128_load(ptr.add(at + 16) as _),
                    v128_load(ptr.add(at + 32) as _),
                    v128_load(ptr.add(at + 48) as _),
                );
                let _ = ck.feed_quad(v0, v1, v2, v3);
                at += 64;
            }
            while at + 16 <= len {
                let cur = v128_load(ptr.add(at) as _);
                if u8x16_bitmask(cur) == 0 {
                    ck.feed_ascii();
                } else {
                    ck.check_block(cur);
                }
                at += 16;
            }
            if at < len {
                let mut tail = [0u8; 16];
                core::ptr::copy_nonoverlapping(ptr.add(at), tail.as_mut_ptr(), len - at);
                let cur = v128_load(tail.as_ptr() as _);
                if u8x16_bitmask(cur) == 0 {
                    ck.feed_ascii();
                } else {
                    ck.check_block(cur);
                }
            }
            ck.finish_ok()
        }
    }
}

#[inline]
fn validate_swar(bytes: &[u8]) -> bool {
    let (ptr, len) = (bytes.as_ptr(), bytes.len());
    let mut at = 0usize;
    // Fast-skip 32-byte pure-ASCII runs before touching `core::str::from_utf8`.
    while at + 32 <= len {
        let w = unsafe {
            (ptr.add(at) as *const u64).read_unaligned()
                | (ptr.add(at + 8) as *const u64).read_unaligned()
                | (ptr.add(at + 16) as *const u64).read_unaligned()
                | (ptr.add(at + 24) as *const u64).read_unaligned()
        };
        if (w & 0x8080_8080_8080_8080) != 0 {
            return core::str::from_utf8(&bytes[at..]).is_ok();
        }
        at += 32;
    }
    core::str::from_utf8(&bytes[at..]).is_ok()
}

/// Fast runtime-dispatched SIMD UTF-8 check (`AVX-512BW` / `AVX2` / `NEON` / `WASM simd128` / SWAR).
#[inline]
pub fn validate_utf8(bytes: &[u8]) -> bool {
    crate::dispatch_arch! {
        avx512(true) => unsafe { x512::validate_avx512(bytes) },
        avx2(true) => unsafe { x2::validate_avx2(bytes) },
        neon(true) => unsafe { neon::validate_neon(bytes) },
        wasm(true) => unsafe { wasm::validate_wasm(bytes) },
        scalar => validate_swar(bytes),
    }
}

#[cold]
#[inline(never)]
pub(crate) fn cold_utf8_error(bytes: &[u8]) -> JsonParseError {
    let off = core::str::from_utf8(bytes)
        .err()
        .map_or(0, |e| e.valid_up_to());
    crate::index_parser::error_at_static(bytes, off, "Invalid UTF-8")
}

/// Validate `bytes` as UTF-8 using runtime-dispatched SIMD and return `&str` or
/// a [`JsonParseError`] at the exact offending byte offset.
#[inline]
pub fn validate_utf8_str(bytes: &[u8]) -> Result<&str, JsonParseError> {
    if validate_utf8(bytes) {
        // SAFETY: `validate_utf8` verified RFC 3629 UTF-8 across the entire slice.
        Ok(unsafe { core::str::from_utf8_unchecked(bytes) })
    } else {
        Err(cold_utf8_error(bytes))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_both(bytes: &[u8]) {
        let want = core::str::from_utf8(bytes).is_ok();
        assert_eq!(
            validate_utf8(bytes),
            want,
            "mismatch on len={} bytes={:?}",
            bytes.len(),
            &bytes[..bytes.len().min(80)]
        );
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        {
            if crate::detect::avx2() {
                assert_eq!(unsafe { x2::validate_avx2(bytes) }, want);
            }
            if crate::detect::avx512bw() {
                assert_eq!(unsafe { x512::validate_avx512(bytes) }, want);
            }
        }
        assert_eq!(validate_swar(bytes), want);
    }

    #[test]
    fn exhaustive_rfc3629_boundaries_and_cross_block_alignments() {
        check_both(b"");
        check_both("Olá, mundo! 日本語 🦝🚀 café".as_bytes());

        let samples: &[&[u8]] = &[
            "\u{007F}".as_bytes(),
            "\u{0080}".as_bytes(),
            "\u{07FF}".as_bytes(),
            "\u{0800}".as_bytes(),
            "\u{D7FF}".as_bytes(),
            "\u{E000}".as_bytes(),
            "\u{FFFF}".as_bytes(),
            "\u{10000}".as_bytes(),
            "\u{10FFFF}".as_bytes(),
        ];
        for pad in (0..=135).chain(253..=257) {
            for seq in samples {
                let mut buf = alloc::vec![b'a'; pad];
                buf.extend_from_slice(seq);
                check_both(&buf);
                buf.extend_from_slice(&[b'z'; 70]);
                check_both(&buf);

                if seq.len() > 1 {
                    for cut in 1..seq.len() {
                        let mut bad = alloc::vec![b'a'; pad];
                        bad.extend_from_slice(&seq[..cut]);
                        check_both(&bad);
                        bad.push(b' ');
                        check_both(&bad);
                        bad.extend_from_slice(&[b'x'; 70]);
                        check_both(&bad);
                    }
                }
            }
        }

        for pad_after in [64, 128, 256, 260, 512] {
            let mut reg = alloc::vec![b' '; 4];
            reg.extend_from_slice("é".as_bytes());
            reg.extend(core::iter::repeat_n(b'a', pad_after));
            reg.push(0x80);
            reg.extend_from_slice(b"tail");
            check_both(&reg);
        }

        for gap_start in [29usize, 61usize] {
            let gap_len = if gap_start == 29 { 32 } else { 64 };
            let mut buf = alloc::vec![b' '; gap_start];
            buf.extend_from_slice(&[0xE2, 0x82, 0xAC]); // "€" ending cleanly at 32 / 64
            buf.extend(core::iter::repeat_n(b' ', gap_len));
            buf.push(0x80);
            buf.extend_from_slice(&[b' '; 63]);
            check_both(&buf);
        }

        let invalid: &[&[u8]] = &[
            &[0x80],
            &[0xBF],
            &[0xC0, 0x80],
            &[0xC1, 0xBF],
            &[0xE0, 0x80, 0x80],
            &[0xE0, 0x9F, 0xBF],
            &[0xED, 0xA0, 0x80], // U+D800 high surrogate
            &[0xED, 0xBF, 0xBF], // U+DFFF low surrogate
            &[0xF0, 0x80, 0x80, 0x80],
            &[0xF0, 0x8F, 0xBF, 0xBF],
            &[0xF4, 0x90, 0x80, 0x80], // U+110000
            &[0xF5, 0x80, 0x80, 0x80],
            &[0xFF],
            &[0xE2, 0x82, 0xAC, 0x80], // 3rd continuation after 3-byte lead
            &[0xF0, 0x9F, 0x92, 0xA9, 0x80], // 4th continuation after 4-byte lead
            &[0xC2, 0xC2, 0x80],
            &[0xE2, 0xE2, 0x82, 0xAC],
        ];
        for pad in [0, 1, 14, 15, 16, 30, 31, 32, 61, 62, 63, 64, 126, 127, 128] {
            for bad_seq in invalid {
                let mut buf = alloc::vec![b' '; pad];
                buf.extend_from_slice(bad_seq);
                check_both(&buf);
                buf.extend_from_slice(&[b' '; 65]);
                check_both(&buf);
            }
        }
    }
}
