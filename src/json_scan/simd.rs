// SPDX-License-Identifier: AGPL-3.0-only

//! SIMD Stage-1 JSON scanners (`AVX-512` VPCLMULQDQ/VBMI/VBMI2/BW, `AVX2` + VPCLMULQDQ, `SSE4.2`, `NEON` + AES/PMULL, `WASM simd128`).

#[allow(unused_imports)]
use super::*;

#[allow(unused_macros)]
macro_rules! def_pub_scan {
    ($(#[$m:meta])* $pub_fn:ident, $sink_fn:ident $(, $doc:literal)?) => {
        def_pub_scan!(@emit [pub unsafe], $(#[$m])* $pub_fn, $sink_fn $(, $doc)?);
    };
    (safe $(#[$m:meta])* $pub_fn:ident, $sink_fn:ident $(, $doc:literal)?) => {
        def_pub_scan!(@emit [pub], $(#[$m])* $pub_fn, $sink_fn $(, $doc)?);
    };
    (@emit [$($qual:tt)*], $(#[$m:meta])* $pub_fn:ident, $sink_fn:ident $(, $doc:literal)?) => {
        $(#[doc = $doc])?
        $(#[$m])*
        $($qual)* fn $pub_fn(bytes: &[u8]) -> StructuralIndex {
            let mut out = None;
            #[allow(unused_unsafe)]
            unsafe { $sink_fn(bytes, StructuralSink::new(&mut out, bytes.len()), Carry::default(), 0, true) };
            out.unwrap()
        }
    };
}

#[allow(unused_macros)]
macro_rules! scan_loop_64 {
    ($bytes:expr, $sink:expr, $carry:expr, $psc:expr, $emit_sentinels:expr, $classify:expr, $px:expr) => {{
        let (mut carry, mut psc, mut at) = ($carry, $psc, 0usize);
        let mut tok_em = ScalarTokEmitter;
        while at + 64 <= $bytes.len() {
            let p = unsafe { $bytes.as_ptr().add(at) };
            let raw = $classify(p);
            compute_and_emit(
                &mut $sink,
                at,
                raw,
                !0u64,
                &mut carry,
                &mut psc,
                $px,
                &mut tok_em,
            );
            at += 64;
        }
        if S::NEEDS_NON_ASCII && $emit_sentinels {
            $sink.note_utf8_validated(crate::utf8::validate_utf8($bytes));
        }
        finish_padded_tail(
            $sink,
            $bytes,
            at,
            carry,
            psc,
            $emit_sentinels,
            $classify,
            $px,
            &mut tok_em,
        );
    }};
}

#[allow(unused_macros)]
macro_rules! scan_step_64 {
    ($raw:expr, $pe:expr, $pis:expr, $px:expr) => {{
        let (q, b) = ($raw.0[2], $raw.0[3]);
        if (b | $pe) == 0 {
            if q == 0 {
                (0u64, $pis)
            } else {
                let s = $px(q) ^ $pis;
                $pis = ((s as i64) >> 63) as u64;
                (q, s)
            }
        } else {
            let tg = q & !esc_parity_step(b, &mut $pe);
            let s = $px(tg) ^ $pis;
            $pis = ((s as i64) >> 63) as u64;
            (tg, s)
        }
    }};
}

#[allow(unused_macros)]
macro_rules! scan_step_pair128 {
    ($r0:expr, $r1:expr, $pe:expr, $pis:expr, $px:expr) => {{
        let (q0, b0, q1, b1) = ($r0.0[2], $r0.0[3], $r1.0[2], $r1.0[3]);
        if (b0 | b1 | $pe) == 0 {
            if (q0 | q1) == 0 {
                (0u64, $pis, 0u64, $pis)
            } else {
                let (x0, x1) = ($px(q0), $px(q1));
                let s0 = x0 ^ $pis;
                let s1 = x1 ^ ((s0 as i64) >> 63) as u64;
                $pis = (((x0 ^ x1 ^ $pis) as i64) >> 63) as u64;
                (q0, s0, q1, s1)
            }
        } else {
            let tg0 = if (b0 | $pe) == 0 {
                q0
            } else {
                q0 & !esc_parity_step(b0, &mut $pe)
            };
            let tg1 = if (b1 | $pe) == 0 {
                q1
            } else {
                q1 & !esc_parity_step(b1, &mut $pe)
            };
            let (x0, x1) = ($px(tg0), $px(tg1));
            let s0 = x0 ^ $pis;
            let s1 = x1 ^ ((s0 as i64) >> 63) as u64;
            $pis = (((x0 ^ x1 ^ $pis) as i64) >> 63) as u64;
            (tg0, s0, tg1, s1)
        }
    }};
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
mod x512 {
    #[allow(unused_imports)]
    use super::*;
    use crate::x86_arch::*;

    const OFFS: [i32; 16] = [
        0x03020100, 0x07060504, 0x0b0a0908, 0x0f0e0d0c, 0x13121110, 0x17161514, 0x1b1a1918,
        0x1f1e1d1c, 0x23222120, 0x27262524, 0x2b2a2928, 0x2f2e2d2c, 0x33323130, 0x37363534,
        0x3b3a3938, 0x3f3e3d3c,
    ];

    #[target_feature(enable = "pclmulqdq")]
    #[inline]
    unsafe fn clmul(x: u64, ones: __m128i) -> u64 {
        _mm_cvtsi128_si64(_mm_clmulepi64_si128(_mm_cvtsi64_si128(x as i64), ones, 0)) as u64
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,popcnt")]
    #[inline]
    unsafe fn write_idx512_vbmi2(tail: &mut *mut u32, idx: u32, bits: u64, offsets: __m512i) {
        if bits == 0 {
            return;
        }
        let count = bits.count_ones() as usize;
        unsafe {
            let (dst, comp, start) = (
                *tail,
                _mm512_maskz_compress_epi8(bits, offsets),
                _mm512_set1_epi32(idx as i32),
            );
            macro_rules! s16 {
                ($off:expr, $p:expr) => {
                    _mm512_storeu_si512(
                        dst.add($off) as _,
                        _mm512_add_epi32(_mm512_cvtepu8_epi32($p), start),
                    )
                };
            }
            s16!(0, _mm512_castsi512_si128(comp));
            if count > 16 {
                s16!(16, _mm512_extracti32x4_epi32(comp, 1));
                if count > 32 {
                    s16!(32, _mm512_extracti32x4_epi32(comp, 2));
                    if count > 48 {
                        s16!(48, _mm512_extracti32x4_epi32(comp, 3));
                    }
                }
            }
            *tail = dst.add(count);
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,popcnt")]
    #[inline]
    unsafe fn write_idx512_bw(tail: &mut *mut u32, idx: u32, bits: u64) {
        if bits == 0 {
            return;
        }
        let mut dst = *tail;
        let base = _mm512_set1_epi32(idx as i32);
        let ramp = _mm512_set_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
        let step16 = _mm512_set1_epi32(16);
        let mut iv = _mm512_add_epi32(base, ramp);
        for shift in [0u32, 16, 32, 48] {
            let m = ((bits >> shift) & 0xFFFF) as __mmask16;
            unsafe { _mm512_mask_compressstoreu_epi32(dst as _, m, iv) };
            dst = unsafe { dst.add(m.count_ones() as usize) };
            iv = _mm512_add_epi32(iv, step16);
        }
        *tail = dst;
    }

    struct Vbmi2TokEmitter(__m512i);
    impl TokEmitter for Vbmi2TokEmitter {
        #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,popcnt")]
        #[inline]
        unsafe fn emit_tok(&mut self, tail: &mut *mut u32, idx: u32, bits: u64) {
            unsafe { write_idx512_vbmi2(tail, idx, bits, self.0) };
        }
    }

    struct BwTokEmitter;
    impl TokEmitter for BwTokEmitter {
        #[target_feature(enable = "avx512f,avx512bw,avx512vl,popcnt")]
        #[inline]
        unsafe fn emit_tok(&mut self, tail: &mut *mut u32, idx: u32, bits: u64) {
            unsafe { write_idx512_bw(tail, idx, bits) };
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    #[inline]
    unsafe fn cls64_shufti(
        v: __m512i,
        ws_t: __m512i,
        op_t: __m512i,
        ctrl_lim: __m512i,
        bit20: __m512i,
        qk: __m512i,
        bk: __m512i,
        ok: __m512i,
        ck: __m512i,
        braces: bool,
    ) -> RawBlock {
        let ws = _mm512_cmpeq_epi8_mask(v, _mm512_shuffle_epi8(ws_t, v));
        let curl = _mm512_or_si512(v, bit20);
        let lteq = _mm512_cmple_epu8_mask(v, ctrl_lim);
        let op = _mm512_cmpeq_epi8_mask(curl, _mm512_shuffle_epi8(op_t, v)) & !lteq;
        let (ob, cb) = if braces {
            (
                _mm512_cmpeq_epi8_mask(curl, ok),
                _mm512_cmpeq_epi8_mask(curl, ck),
            )
        } else {
            (0, 0)
        };
        (
            [
                ws,
                op,
                _mm512_cmpeq_epi8_mask(v, qk),
                _mm512_cmpeq_epi8_mask(v, bk),
                lteq,
                ob,
                cb,
            ],
            false,
        )
    }

    macro_rules! scan_avx512_body {
        ($bytes:expr, $sink:expr, $carry:expr, $psc:expr, $emit_sentinels:expr, $mk_em:expr) => {{
            let len = $bytes.len();
            let mut pis = 0u64.wrapping_sub(u64::from($carry.in_string));
            let mut pe = u64::from($carry.run && $carry.parity);
            unsafe {
                let ws_t = _mm512_broadcast_i32x4(_mm_loadu_si128(WS_SHUFTI.as_ptr() as _));
                let op_t = _mm512_broadcast_i32x4(_mm_loadu_si128(OP_SHUFTI.as_ptr() as _));
                let (ctrl_lim, bit20, qk, bk, ok, ck) = (
                    _mm512_set1_epi8(0x1F),
                    _mm512_set1_epi8(0x20),
                    _mm512_set1_epi8(b'"' as i8),
                    _mm512_set1_epi8(b'\\' as i8),
                    _mm512_set1_epi8(b'{' as i8),
                    _mm512_set1_epi8(b'}' as i8),
                );
                let (ones, offs, pad_ws) = (
                    _mm_set1_epi64x(-1),
                    _mm512_loadu_si512(OFFS.as_ptr() as _),
                    _mm512_set1_epi8(b' ' as i8),
                );
                let mut tok_em = $mk_em(offs);
                macro_rules! emit512 {
                    ($a:expr, $raw:expr, $tg:expr, $in_s:expr, $vm:expr) => {
                        if S::IS_STRUCTURAL {
                            simd_emit_structural(&mut $sink, $a, $raw, $tg, $in_s, $vm);
                        } else {
                            simd_emit_block(
                                &mut $sink,
                                $a,
                                $raw,
                                $tg,
                                $in_s,
                                $vm,
                                &mut $psc,
                                &mut tok_em,
                            );
                        }
                    };
                }
                let (src, mut at, end128) = ($bytes.as_ptr(), 0usize, len & !127);
                let mut has_na = false;
                let mut utf8_ck = crate::utf8::x512::Avx512Utf8Checker::new();
                while at < end128 {
                    let (v0, v1) = (
                        _mm512_loadu_si512(src.add(at) as _),
                        _mm512_loadu_si512(src.add(at + 64) as _),
                    );
                    if S::NEEDS_NON_ASCII {
                        if $emit_sentinels {
                            if utf8_ck.feed_pair(v0, v1) {
                                has_na = true;
                            }
                        } else if _mm512_movepi8_mask(_mm512_or_si512(v0, v1)) != 0 {
                            has_na = true;
                        }
                    }
                    let (r0, r1) = (
                        cls64_shufti(
                            v0,
                            ws_t,
                            op_t,
                            ctrl_lim,
                            bit20,
                            qk,
                            bk,
                            ok,
                            ck,
                            S::NEEDS_BRACES,
                        ),
                        cls64_shufti(
                            v1,
                            ws_t,
                            op_t,
                            ctrl_lim,
                            bit20,
                            qk,
                            bk,
                            ok,
                            ck,
                            S::NEEDS_BRACES,
                        ),
                    );
                    let (t0, in0, t1, in1) =
                        scan_step_pair128!(r0, r1, pe, pis, |q| clmul(q, ones));
                    emit512!(at, r0, t0, in0, !0);
                    emit512!(at + 64, r1, t1, in1, !0);
                    at += 128;
                }
                while at < len {
                    let rem = len - at;
                    let vm = if rem >= 64 { !0u64 } else { (1u64 << rem) - 1 };
                    let v = if rem >= 64 {
                        _mm512_loadu_si512(src.add(at) as _)
                    } else {
                        _mm512_mask_loadu_epi8(pad_ws, vm, src.add(at) as _)
                    };
                    if S::NEEDS_NON_ASCII {
                        if _mm512_movepi8_mask(v) == 0 {
                            if $emit_sentinels {
                                utf8_ck.feed_ascii();
                            }
                        } else {
                            has_na = true;
                            if $emit_sentinels {
                                utf8_ck.check_block(v);
                            }
                        }
                    }
                    let raw = cls64_shufti(
                        v,
                        ws_t,
                        op_t,
                        ctrl_lim,
                        bit20,
                        qk,
                        bk,
                        ok,
                        ck,
                        S::NEEDS_BRACES,
                    );
                    let tg = raw.0[2] & !esc_parity_step(raw.0[3], &mut pe);
                    let in_s = clmul(tg, ones) ^ pis;
                    pis = ((in_s as i64) >> 63) as u64;
                    emit512!(at, raw, tg, in_s, vm);
                    at += rem.min(64);
                }
                if S::NEEDS_NON_ASCII {
                    $sink.note_non_ascii(has_na);
                    if $emit_sentinels {
                        $sink.note_utf8_validated(utf8_ck.finish_ok());
                    }
                }
                $sink.finish_with_sentinels(len, pis != 0, $emit_sentinels);
            }
        }};
    }

    #[target_feature(
        enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,pclmulqdq,popcnt,bmi1,bmi2,lzcnt"
    )]
    pub(crate) unsafe fn avx512_scan_sink_seeded<S: ScanSink>(
        bytes: &[u8],
        mut sink: S,
        carry: Carry,
        mut psc: u64,
        emit_sentinels: bool,
    ) {
        scan_avx512_body!(bytes, sink, carry, psc, emit_sentinels, Vbmi2TokEmitter);
    }
    #[cfg(test)]
    #[target_feature(
        enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,pclmulqdq,popcnt,bmi1,bmi2,lzcnt"
    )]
    pub(crate) unsafe fn avx512_scan_sink<S: ScanSink>(bytes: &[u8], sink: S) {
        unsafe { avx512_scan_sink_seeded(bytes, sink, Carry::default(), 0, true) };
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,pclmulqdq,popcnt,bmi1,bmi2,lzcnt")]
    pub(crate) unsafe fn avx512bw_scan_sink<S: ScanSink>(
        bytes: &[u8],
        mut sink: S,
        carry: Carry,
        mut psc: u64,
        emit_sentinels: bool,
    ) {
        scan_avx512_body!(bytes, sink, carry, psc, emit_sentinels, |_| BwTokEmitter);
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,popcnt")]
    pub(crate) unsafe fn extract_words_vbmi2(
        words: &[u64],
        base_byte: u32,
        mut dst: *mut u32,
        chunk_count: usize,
    ) {
        let ramp = _mm512_set_epi8(
            63, 62, 61, 60, 59, 58, 57, 56, 55, 54, 53, 52, 51, 50, 49, 48, 47, 46, 45, 44, 43, 42,
            41, 40, 39, 38, 37, 36, 35, 34, 33, 32, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20,
            19, 18, 17, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
        );
        let chunk_end = unsafe { dst.add(chunk_count) };
        let mut idx = base_byte;
        for &w in words {
            if w != 0 {
                if unsafe { chunk_end.offset_from(dst) } >= 64 {
                    unsafe { write_idx512_vbmi2(&mut dst, idx, w, ramp) };
                } else {
                    let mut bits = w;
                    while bits != 0 {
                        unsafe {
                            dst.write(idx + bits.trailing_zeros());
                            dst = dst.add(1);
                        }
                        bits &= bits.wrapping_sub(1);
                    }
                }
            }
            idx = idx.wrapping_add(64);
        }
    }

    def_pub_scan!(
        #[target_feature(
            enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,pclmulqdq,popcnt,bmi1,bmi2,lzcnt"
        )]
        scan_avx512,
        avx512_scan_sink_seeded,
        "# Safety\nCaller must ensure AVX-512F/BW/VL/VBMI2, PCLMULQDQ, POPCNT, BMI1/2, and LZCNT."
    );
}
#[cfg(all(test, target_arch = "x86_64", target_feature = "sse2"))]
pub(crate) use x512::avx512_scan_sink;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
pub use x512::scan_avx512;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
pub(crate) use x512::{avx512_scan_sink_seeded, avx512bw_scan_sink, extract_words_vbmi2};

crate::x86_sse2! {
mod x86 {
    #[allow(unused_imports)]
use super::*;
    use crate::x86_arch::*;
    macro_rules! shufti_classify_x86 {
        ($v:expr, $ws_t:expr, $op_t:expr, $or:ident, $s1:ident, $shuf:ident, $eq:ident, $maxu8:ident, $andnot:ident) => {{
            let ws = $eq($v, $shuf($ws_t, $v));
            let curl = $or($v, $s1(0x20));
            let ctrl = $s1(0x1F);
            let lteq = $eq($maxu8($v, ctrl), ctrl);
            let op = $andnot(lteq, $eq(curl, $shuf($op_t, $v)));
            (ws, curl, lteq, op)
        }};
    }
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn cls32_avx2_vec(v: __m256i, ws_t: __m256i, op_t: __m256i, braces: bool) -> [u32; 7] {
        let (ws, curl, lteq, op) = shufti_classify_x86!(
            v, ws_t, op_t, _mm256_or_si256, _mm256_set1_epi8, _mm256_shuffle_epi8,
            _mm256_cmpeq_epi8, _mm256_max_epu8, _mm256_andnot_si256
        );
        let mm = |x| _mm256_movemask_epi8(x) as u32;
        let (ob, cb) = if braces { (mm(_mm256_cmpeq_epi8(curl, _mm256_set1_epi8(b'{' as i8))), mm(_mm256_cmpeq_epi8(curl, _mm256_set1_epi8(b'}' as i8)))) } else { (0, 0) };
        [mm(ws), mm(op), mm(_mm256_cmpeq_epi8(v, _mm256_set1_epi8(b'"' as i8))), mm(_mm256_cmpeq_epi8(v, _mm256_set1_epi8(b'\\' as i8))), mm(lteq), ob, cb]
    }
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn cls64_avx2_utf8(
        p: *const u8,
        ws_t: __m256i,
        op_t: __m256i,
        b: bool,
        has_na: &mut bool,
        utf8_ck: &mut crate::utf8::x2::Avx2Utf8Checker,
        na: bool,
        check_utf8: bool,
    ) -> RawBlock {
        unsafe {
            let v0 = _mm256_loadu_si256(p as _);
            let v1 = _mm256_loadu_si256(p.add(32) as _);
            if na {
                if check_utf8 {
                    if utf8_ck.feed_pair(v0, v1) {
                        *has_na = true;
                    }
                } else if _mm256_movemask_epi8(_mm256_or_si256(v0, v1)) != 0 {
                    *has_na = true;
                }
            }
            join2_block(cls32_avx2_vec(v0, ws_t, op_t, b), cls32_avx2_vec(v1, ws_t, op_t, b), false)
        }
    }
    #[target_feature(enable = "ssse3,sse4.1,sse4.2")]
    #[inline]
    unsafe fn cls16_sse(ptr: *const u8, braces: bool, non_ascii: bool) -> ([u16; 7], __m128i) {
        unsafe {
            let (v, ws_t, op_t) = (_mm_loadu_si128(ptr as _), _mm_loadu_si128(WS_SHUFTI.as_ptr() as _), _mm_loadu_si128(OP_SHUFTI.as_ptr() as _));
            let (ws, curl, lteq, op) = shufti_classify_x86!(
                v, ws_t, op_t, _mm_or_si128, _mm_set1_epi8, _mm_shuffle_epi8,
                _mm_cmpeq_epi8, _mm_max_epu8, _mm_andnot_si128
            );
            let mm = |x| _mm_movemask_epi8(x) as u16;
            let (ob, cb) = if braces { (mm(_mm_cmpeq_epi8(curl, _mm_set1_epi8(b'{' as i8))), mm(_mm_cmpeq_epi8(curl, _mm_set1_epi8(b'}' as i8)))) } else { (0, 0) };
            ([mm(ws), mm(op), mm(_mm_cmpeq_epi8(v, _mm_set1_epi8(b'"' as i8))), mm(_mm_cmpeq_epi8(v, _mm_set1_epi8(b'\\' as i8))), mm(lteq), ob, cb], if non_ascii { v } else { _mm_setzero_si128() })
        }
    }
    #[target_feature(enable = "ssse3,sse4.1,sse4.2")]
    #[inline]
    unsafe fn cls64_sse(p: *const u8, b: bool, na: bool) -> RawBlock {
        unsafe {
            let (q0, q1, q2, q3) = (cls16_sse(p, b, na), cls16_sse(p.add(16), b, na), cls16_sse(p.add(32), b, na), cls16_sse(p.add(48), b, na));
            let has_na = na && _mm_movemask_epi8(_mm_or_si128(_mm_or_si128(q0.1, q1.1), _mm_or_si128(q2.1, q3.1))) != 0;
            fold4_block([q0.0, q1.0, q2.0, q3.0], has_na)
        }
    }
    /// Inclusive prefix-XOR of a 64-bit word via `pclmulqdq`.
    #[target_feature(enable = "pclmulqdq")]
    #[inline]
    pub(crate) unsafe fn prefix_xor_clmul(x: u64) -> u64 {
        #[cfg(target_arch = "x86_64")]
        { _mm_cvtsi128_si64(_mm_clmulepi64_si128(_mm_cvtsi64_si128(x as i64), _mm_set1_epi64x(-1), 0)) as u64 }
        #[cfg(target_arch = "x86")]
        unsafe {
            let mut out = [0u64; 2];
            _mm_storeu_si128(out.as_mut_ptr() as _, _mm_clmulepi64_si128(_mm_set_epi32(0, 0, (x >> 32) as i32, x as i32), _mm_set1_epi32(-1), 0));
            u64::from_le(out[0])
        }
    }
    struct Split32TokEmitter;
    impl TokEmitter for Split32TokEmitter {
        #[target_feature(enable = "bmi1,bmi2,popcnt,lzcnt")]
        #[inline]
        unsafe fn emit_tok(&mut self, tail: &mut *mut u32, idx: u32, bits: u64) {
            unsafe { write_indices_split32_ptr(tail, idx, bits) };
        }
    }
    macro_rules! scan_avx2_step {
        (true, $r0:expr, $r1:expr, $pe:expr, $pis:expr, $ones256:expr) => {{
            let tg0 = if ($r0.0[3] | $pe) == 0 {
                $r0.0[2]
            } else {
                $r0.0[2] & !esc_parity_step($r0.0[3], &mut $pe)
            };
            let tg1 = if ($r1.0[3] | $pe) == 0 {
                $r1.0[2]
            } else {
                $r1.0[2] & !esc_parity_step($r1.0[3], &mut $pe)
            };
            let qm = _mm256_set_epi64x(0, tg1 as i64, 0, tg0 as i64);
            let px = _mm256_clmulepi64_epi128::<0x00>(qm, $ones256);
            #[cfg(target_arch = "x86_64")]
            let (x0, x1) = (
                _mm_cvtsi128_si64(_mm256_castsi256_si128(px)) as u64,
                _mm_cvtsi128_si64(_mm256_extracti128_si256(px, 1)) as u64,
            );
            #[cfg(target_arch = "x86")]
            let (x0, x1) = {
                let mut out = [0u64; 4];
                unsafe { _mm256_storeu_si256(out.as_mut_ptr() as _, px) };
                (out[0], out[2])
            };
            let s0 = x0 ^ $pis;
            let s1 = x1 ^ ((s0 as i64) >> 63) as u64;
            $pis = (((x0 ^ x1 ^ $pis) as i64) >> 63) as u64;
            (tg0, s0, tg1, s1)
        }};
        (false, $r0:expr, $r1:expr, $pe:expr, $pis:expr, $ones256:expr) => {
            scan_step_pair128!($r0, $r1, $pe, $pis, |q| unsafe { prefix_xor_clmul(q) })
        };
    }
    macro_rules! scan_avx2_body {
        ($use_vpclmul:tt, $bytes:expr, $sink:expr, $carry:expr, $psc:expr, $emit_sentinels:expr, $tok_em_init:expr) => {{
            let len = $bytes.len();
            let mut pis = 0u64.wrapping_sub(u64::from($carry.in_string));
            let mut pe = u64::from($carry.run && $carry.parity);
            let (mut at, end128) = (0usize, len & !127);
            let (ws_t, op_t) = unsafe {
                (
                    _mm256_broadcastsi128_si256(_mm_loadu_si128(WS_SHUFTI.as_ptr() as _)),
                    _mm256_broadcastsi128_si256(_mm_loadu_si128(OP_SHUFTI.as_ptr() as _)),
                )
            };
            let mut has_na = false;
            let mut utf8_ck = unsafe { crate::utf8::x2::Avx2Utf8Checker::new() };
            let ones256 = _mm256_set1_epi64x(-1);
            let _ = ones256;
            let mut tok_em = $tok_em_init;
            macro_rules! emit_blk {
                ($a:expr, $raw:expr, $tg:expr, $in_s:expr) => {
                    if S::IS_STRUCTURAL {
                        simd_emit_structural(&mut $sink, $a, $raw, $tg, $in_s, !0);
                    } else {
                        simd_emit_block(&mut $sink, $a, $raw, $tg, $in_s, !0, &mut $psc, &mut tok_em);
                    }
                };
            }
            while at < end128 {
                let (r0, r1) = unsafe {
                    (
                        cls64_avx2_utf8($bytes.as_ptr().add(at), ws_t, op_t, S::NEEDS_BRACES, &mut has_na, &mut utf8_ck, S::NEEDS_NON_ASCII, $emit_sentinels),
                        cls64_avx2_utf8($bytes.as_ptr().add(at + 64), ws_t, op_t, S::NEEDS_BRACES, &mut has_na, &mut utf8_ck, S::NEEDS_NON_ASCII, $emit_sentinels),
                    )
                };
                let (t0, in0, t1, in1) = scan_avx2_step!($use_vpclmul, r0, r1, pe, pis, ones256);
                emit_blk!(at, r0, t0, in0);
                emit_blk!(at + 64, r1, t1, in1);
                at += 128;
            }
            if at + 64 <= len {
                let raw = unsafe { cls64_avx2_utf8($bytes.as_ptr().add(at), ws_t, op_t, S::NEEDS_BRACES, &mut has_na, &mut utf8_ck, S::NEEDS_NON_ASCII, $emit_sentinels) };
                let (tg, in_s) = scan_step_64!(raw, pe, pis, |q| unsafe { prefix_xor_clmul(q) });
                emit_blk!(at, raw, tg, in_s);
                at += 64;
            }
            let carry_out = Carry { in_string: pis != 0, run: pe != 0, parity: pe != 0 };
            if at < len {
                let (mut buf, rem) = ([b' '; 64], len - at);
                unsafe { core::ptr::copy_nonoverlapping($bytes.as_ptr().add(at), buf.as_mut_ptr(), rem) };
                let raw = unsafe {
                    cls64_avx2_utf8(buf.as_ptr(), ws_t, op_t, S::NEEDS_BRACES, &mut has_na, &mut utf8_ck, S::NEEDS_NON_ASCII, $emit_sentinels)
                };
                let mut c2 = carry_out;
                compute_and_emit(
                    &mut $sink,
                    at,
                    raw,
                    (1u64 << rem) - 1,
                    &mut c2,
                    &mut $psc,
                    |v| unsafe { prefix_xor_clmul(v) },
                    &mut ScalarTokEmitter,
                );
                if S::NEEDS_NON_ASCII {
                    $sink.note_non_ascii(has_na);
                    if $emit_sentinels {
                        $sink.note_utf8_validated(unsafe { utf8_ck.finish_ok() });
                    }
                }
                $sink.finish_with_sentinels(len, c2.in_string, $emit_sentinels);
            } else {
                if S::NEEDS_NON_ASCII {
                    $sink.note_non_ascii(has_na);
                    if $emit_sentinels {
                        $sink.note_utf8_validated(unsafe { utf8_ck.finish_ok() });
                    }
                }
                $sink.finish_with_sentinels(len, carry_out.in_string, $emit_sentinels);
            }
        }};
    }
    #[target_feature(enable = "avx2,vpclmulqdq,pclmulqdq,bmi1,bmi2,lzcnt,popcnt")]
    pub(crate) unsafe fn avx2_vpclmul_scan_sink_seeded<S: ScanSink>(
        bytes: &[u8], mut sink: S, carry: Carry, mut psc: u64, emit_sentinels: bool,
    ) {
        scan_avx2_body!(true, bytes, sink, carry, psc, emit_sentinels, Split32TokEmitter);
    }
    #[target_feature(enable = "avx2,pclmulqdq")]
    pub(crate) unsafe fn avx2_scan_sink_seeded<S: ScanSink>(
        bytes: &[u8], mut sink: S, carry: Carry, mut psc: u64, emit_sentinels: bool,
    ) {
        #[target_feature(enable = "avx2,pclmulqdq,bmi1,bmi2,lzcnt,popcnt")]
        unsafe fn bmi<S: ScanSink>(b: &[u8], mut s: S, c: Carry, mut p: u64, es: bool) {
            scan_avx2_body!(false, b, s, c, p, es, Split32TokEmitter);
        }
        if crate::detect::bmi2_popcnt() {
            unsafe { bmi(bytes, sink, carry, psc, emit_sentinels) };
        } else {
            scan_avx2_body!(false, bytes, sink, carry, psc, emit_sentinels, ScalarTokEmitter);
        }
    }
    #[cfg(all(test, target_arch = "x86_64"))]
    #[target_feature(enable = "avx2,pclmulqdq")]
    pub(crate) unsafe fn avx2_scan_sink<S: ScanSink>(bytes: &[u8], sink: S) {
        unsafe { avx2_scan_sink_seeded(bytes, sink, Carry::default(), 0, true) };
    }
    #[inline(always)]
    unsafe fn scan_sse_blocks<const CLMUL: bool, S: ScanSink>(
        bytes: &[u8], mut sink: S, carry: Carry, psc: u64, emit_sentinels: bool,
    ) {
        scan_loop_64!(bytes, sink, carry, psc, emit_sentinels, |p| unsafe { cls64_sse(p, S::NEEDS_BRACES, S::NEEDS_NON_ASCII) }, |v| if CLMUL { unsafe { prefix_xor_clmul(v) } } else { prefix_xor(v) });
    }
    #[target_feature(enable = "ssse3,sse4.1,sse4.2")]
    pub(crate) unsafe fn sse42_scan_sink_seeded<S: ScanSink>(
        bytes: &[u8], sink: S, carry: Carry, psc: u64, emit_sentinels: bool,
    ) {
        #[target_feature(enable = "ssse3,sse4.1,sse4.2,pclmulqdq")]
        unsafe fn with_clmul<S: ScanSink>(b: &[u8], s: S, c: Carry, p: u64, es: bool) {
            unsafe { scan_sse_blocks::<true, S>(b, s, c, p, es) };
        }
        #[target_feature(enable = "ssse3,sse4.1,sse4.2")]
        unsafe fn no_clmul<S: ScanSink>(b: &[u8], s: S, c: Carry, p: u64, es: bool) {
            unsafe { scan_sse_blocks::<false, S>(b, s, c, p, es) };
        }
        if crate::detect::pclmulqdq() {
            unsafe { with_clmul(bytes, sink, carry, psc, emit_sentinels) };
        } else {
            unsafe { no_clmul(bytes, sink, carry, psc, emit_sentinels) };
        }
    }
    def_pub_scan!(#[target_feature(enable = "avx2,pclmulqdq")] scan_avx2, avx2_scan_sink_seeded, "# Safety\nCaller must ensure AVX2 and PCLMULQDQ.");
    def_pub_scan!(#[target_feature(enable = "ssse3,sse4.1,sse4.2")] scan_sse42, sse42_scan_sink_seeded, "# Safety\nCaller must ensure SSSE3, SSE4.1, and SSE4.2.");
    #[target_feature(enable = "avx2")]
    pub unsafe fn classify16_avx2_inner(bytes: &[u8; 16]) -> Classified16 {
        unsafe {
            let (v, ws_t, op_t) = (_mm_loadu_si128(bytes.as_ptr() as _), _mm_loadu_si128(WS_SHUFTI.as_ptr() as _), _mm_loadu_si128(OP_SHUFTI.as_ptr() as _));
            let (ws, _, _, op) = shufti_classify_x86!(
                v, ws_t, op_t, _mm_or_si128, _mm_set1_epi8, _mm_shuffle_epi8,
                _mm_cmpeq_epi8, _mm_max_epu8, _mm_andnot_si128
            );
            let (q, bs) = (_mm_cmpeq_epi8(v, _mm_set1_epi8(b'"' as i8)), _mm_cmpeq_epi8(v, _mm_set1_epi8(b'\\' as i8)));
            let code_bytes = _mm_or_si128(_mm_or_si128(_mm_and_si128(_mm_or_si128(ws, op), _mm_set1_epi8(1)), _mm_and_si128(q, _mm_set1_epi8(2))), _mm_and_si128(bs, _mm_set1_epi8(3)));
            let folded = _mm_maddubs_epi16(code_bytes, _mm_set1_epi32(0x0401_0401));
            let compact = _mm_shuffle_epi8(_mm_madd_epi16(folded, _mm_set1_epi32(0x0010_0001)), _mm_setr_epi8(0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1));
            Classified16 { code: _mm_cvtsi128_si32(compact) as u32, whitespace: (_mm_movemask_epi8(ws) as u32 & 0xFFFF) as u16, backslash: (_mm_movemask_epi8(bs) as u32 & 0xFFFF) as u16 }
        }
    }
}
pub use x86::{scan_avx2, scan_sse42};
pub(crate) use x86::{avx2_scan_sink_seeded, avx2_vpclmul_scan_sink_seeded, classify16_avx2_inner, prefix_xor_clmul, sse42_scan_sink_seeded};
#[cfg(all(test, target_arch = "x86_64"))]
pub(crate) use x86::avx2_scan_sink;
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod xneon {
    #[allow(unused_imports)]
    use super::*;
    use core::arch::aarch64::*;

    #[inline(always)]
    pub(crate) unsafe fn neon_movemask_bulk(
        p0: uint8x16_t,
        p1: uint8x16_t,
        p2: uint8x16_t,
        p3: uint8x16_t,
    ) -> u64 {
        unsafe {
            let (t0, t1) = (vsriq_n_u8::<1>(p1, p0), vsriq_n_u8::<1>(p3, p2));
            vget_lane_u64::<0>(vreinterpret_u64_u8(vshrn_n_u16::<4>(vreinterpretq_u16_u8(
                vsriq_n_u8::<4>(vsriq_n_u8::<2>(t1, t0), vsriq_n_u8::<2>(t1, t0)),
            ))))
        }
    }

    #[inline(always)]
    unsafe fn cls64(
        ptr: *const u8,
        braces: bool,
        na_vec: &mut uint8x16_t,
        non_ascii: bool,
    ) -> RawBlock {
        unsafe {
            let (ws_t, op_t, nib, ctrl, bit20) = (
                vld1q_u8(WS_SHUFTI.as_ptr()),
                vld1q_u8(OP_SHUFTI.as_ptr()),
                vdupq_n_u8(0x0F),
                vdupq_n_u8(0x1F),
                vdupq_n_u8(0x20),
            );
            let x = vld4q_u8(ptr);
            if non_ascii {
                *na_vec = vorrq_u8(*na_vec, vorrq_u8(vorrq_u8(x.0, x.1), vorrq_u8(x.2, x.3)));
            }
            let lo = (
                vandq_u8(x.0, nib),
                vandq_u8(x.1, nib),
                vandq_u8(x.2, nib),
                vandq_u8(x.3, nib),
            );
            let eq4 = |a: (uint8x16_t, uint8x16_t, uint8x16_t, uint8x16_t), k: uint8x16_t| {
                neon_movemask_bulk(
                    vceqq_u8(a.0, k),
                    vceqq_u8(a.1, k),
                    vceqq_u8(a.2, k),
                    vceqq_u8(a.3, k),
                )
            };
            let ws = neon_movemask_bulk(
                vceqq_u8(x.0, vqtbl1q_u8(ws_t, lo.0)),
                vceqq_u8(x.1, vqtbl1q_u8(ws_t, lo.1)),
                vceqq_u8(x.2, vqtbl1q_u8(ws_t, lo.2)),
                vceqq_u8(x.3, vqtbl1q_u8(ws_t, lo.3)),
            );
            let c = (
                vorrq_u8(x.0, bit20),
                vorrq_u8(x.1, bit20),
                vorrq_u8(x.2, bit20),
                vorrq_u8(x.3, bit20),
            );
            let le = (
                vcleq_u8(x.0, ctrl),
                vcleq_u8(x.1, ctrl),
                vcleq_u8(x.2, ctrl),
                vcleq_u8(x.3, ctrl),
            );
            let op = neon_movemask_bulk(
                vbicq_u8(vceqq_u8(c.0, vqtbl1q_u8(op_t, lo.0)), le.0),
                vbicq_u8(vceqq_u8(c.1, vqtbl1q_u8(op_t, lo.1)), le.1),
                vbicq_u8(vceqq_u8(c.2, vqtbl1q_u8(op_t, lo.2)), le.2),
                vbicq_u8(vceqq_u8(c.3, vqtbl1q_u8(op_t, lo.3)), le.3),
            );
            let xs = (x.0, x.1, x.2, x.3);
            (
                [
                    ws,
                    op,
                    eq4(xs, vdupq_n_u8(b'"')),
                    eq4(xs, vdupq_n_u8(b'\\')),
                    neon_movemask_bulk(le.0, le.1, le.2, le.3),
                    if braces { eq4(c, vdupq_n_u8(b'{')) } else { 0 },
                    if braces { eq4(c, vdupq_n_u8(b'}')) } else { 0 },
                ],
                false,
            )
        }
    }

    #[inline(always)]
    unsafe fn scan_neon_core<S: ScanSink>(
        bytes: &[u8],
        mut sink: S,
        carry: Carry,
        mut psc: u64,
        emit_sentinels: bool,
        px: impl Fn(u64) -> u64 + Copy,
    ) {
        let len = bytes.len();
        let mut pis = 0u64.wrapping_sub(u64::from(carry.in_string));
        let mut pe = u64::from(carry.run && carry.parity);
        let (mut at, end128, mut na_vec) = (0usize, len & !127, unsafe { vdupq_n_u8(0) });
        let mut utf8_ck = unsafe { crate::utf8::neon::NeonUtf8Checker::new() };
        let mut has_na_ck = false;
        let check_utf8 = S::NEEDS_NON_ASCII && emit_sentinels;
        let emit = |s: &mut S, a: usize, raw: RawBlock, tg: u64, in_s: u64, ps: &mut u64| {
            if S::IS_STRUCTURAL {
                simd_emit_structural(s, a, raw, tg, in_s, !0);
            } else {
                simd_emit_block(s, a, raw, tg, in_s, !0, ps, &mut ScalarTokEmitter);
            }
        };
        while at < end128 {
            if check_utf8 {
                if unsafe { utf8_ck.feed_quad_ptr(bytes.as_ptr().add(at)) } {
                    has_na_ck = true;
                }
                if unsafe { utf8_ck.feed_quad_ptr(bytes.as_ptr().add(at + 64)) } {
                    has_na_ck = true;
                }
            }
            let r0 = unsafe {
                cls64(
                    bytes.as_ptr().add(at),
                    S::NEEDS_BRACES,
                    &mut na_vec,
                    S::NEEDS_NON_ASCII && !check_utf8,
                )
            };
            let r1 = unsafe {
                cls64(
                    bytes.as_ptr().add(at + 64),
                    S::NEEDS_BRACES,
                    &mut na_vec,
                    S::NEEDS_NON_ASCII && !check_utf8,
                )
            };
            let (t0, in0, t1, in1) = scan_step_pair128!(r0, r1, pe, pis, px);
            emit(&mut sink, at, r0, t0, in0, &mut psc);
            emit(&mut sink, at + 64, r1, t1, in1, &mut psc);
            at += 128;
        }
        if at + 64 <= len {
            if check_utf8 && unsafe { utf8_ck.feed_quad_ptr(bytes.as_ptr().add(at)) } {
                has_na_ck = true;
            }
            let raw = unsafe {
                cls64(
                    bytes.as_ptr().add(at),
                    S::NEEDS_BRACES,
                    &mut na_vec,
                    S::NEEDS_NON_ASCII && !check_utf8,
                )
            };
            let (tg, in_s) = scan_step_64!(raw, pe, pis, px);
            emit(&mut sink, at, raw, tg, in_s, &mut psc);
            at += 64;
        }
        let mut carry_out = Carry {
            in_string: pis != 0,
            run: pe != 0,
            parity: pe != 0,
        };
        if at < len {
            let (mut buf, rem) = ([b' '; 64], len - at);
            unsafe {
                core::ptr::copy_nonoverlapping(bytes.as_ptr().add(at), buf.as_mut_ptr(), rem)
            };
            if check_utf8 && unsafe { utf8_ck.feed_quad_ptr(buf.as_ptr()) } {
                has_na_ck = true;
            }
            let raw = unsafe {
                cls64(
                    buf.as_ptr(),
                    S::NEEDS_BRACES,
                    &mut na_vec,
                    S::NEEDS_NON_ASCII && !check_utf8,
                )
            };
            compute_and_emit(
                &mut sink,
                at,
                raw,
                (1u64 << rem) - 1,
                &mut carry_out,
                &mut psc,
                px,
                &mut ScalarTokEmitter,
            );
        }
        if S::NEEDS_NON_ASCII {
            if check_utf8 {
                sink.note_non_ascii(has_na_ck);
                sink.note_utf8_validated(unsafe { utf8_ck.finish_ok() });
            } else {
                let has_na = unsafe { vmaxvq_u8(na_vec) } >= 0x80;
                sink.note_non_ascii(has_na);
            }
        }
        sink.finish_with_sentinels(len, carry_out.in_string, emit_sentinels);
    }

    #[target_feature(enable = "neon,aes")]
    unsafe fn neon_pmull_scan_sink<S: ScanSink>(
        bytes: &[u8],
        sink: S,
        carry: Carry,
        psc: u64,
        emit_sentinels: bool,
    ) {
        unsafe {
            scan_neon_core(bytes, sink, carry, psc, emit_sentinels, |q| {
                vmull_p64(q, !0u64) as u64
            })
        };
    }

    def_pub_scan!(safe scan_neon, neon_scan_sink_seeded);
    pub(crate) fn neon_scan_sink_seeded<S: ScanSink>(
        bytes: &[u8],
        sink: S,
        carry: Carry,
        psc: u64,
        emit_sentinels: bool,
    ) {
        if crate::detect::aarch64_pmull() {
            unsafe { neon_pmull_scan_sink(bytes, sink, carry, psc, emit_sentinels) };
        } else {
            unsafe { scan_neon_core(bytes, sink, carry, psc, emit_sentinels, prefix_xor) };
        }
    }
}
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
pub use xneon::scan_neon;
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
pub(crate) use xneon::{neon_movemask_bulk, neon_scan_sink_seeded};

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod xwasm {
    #[allow(unused_imports)]
    use super::*;
    use core::arch::wasm32::*;
    const WS_T: v128 = u8x16(
        b' ', 100, 100, 100, 17, 100, 113, 2, 100, b'\t', b'\n', 112, 100, b'\r', 100, 100,
    );
    const OP_T: v128 = u8x16(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, b':', b'{', b',', b'}', 0, 0);
    #[inline(always)]
    unsafe fn cls16(ptr: *const u8, braces: bool, non_ascii: bool) -> ([u16; 7], v128) {
        let v = unsafe { v128_load(ptr as _) };
        let lo = v128_and(v, u8x16_splat(0x0F));
        let (ws, curl, lteq) = (
            u8x16_eq(v, u8x16_swizzle(WS_T, lo)),
            v128_or(v, u8x16_splat(0x20)),
            u8x16_le(v, u8x16_splat(0x1F)),
        );
        let op = v128_andnot(u8x16_eq(curl, u8x16_swizzle(OP_T, lo)), lteq);
        let (ob, cb) = if braces {
            (
                u8x16_bitmask(u8x16_eq(curl, u8x16_splat(b'{'))),
                u8x16_bitmask(u8x16_eq(curl, u8x16_splat(b'}'))),
            )
        } else {
            (0, 0)
        };
        (
            [
                u8x16_bitmask(ws),
                u8x16_bitmask(op),
                u8x16_bitmask(u8x16_eq(v, u8x16_splat(b'"'))),
                u8x16_bitmask(u8x16_eq(v, u8x16_splat(b'\\'))),
                u8x16_bitmask(lteq),
                ob,
                cb,
            ],
            if non_ascii { v } else { u8x16_splat(0) },
        )
    }
    #[inline(always)]
    unsafe fn cls64_utf8(
        b: *const u8,
        br: bool,
        na: bool,
        check_utf8: bool,
        utf8_ck: &mut crate::utf8::wasm::WasmUtf8Checker,
    ) -> RawBlock {
        unsafe {
            let (q0, q1, q2, q3) = (
                cls16(b, br, na),
                cls16(b.add(16), br, na),
                cls16(b.add(32), br, na),
                cls16(b.add(48), br, na),
            );
            let has_na = if na {
                if check_utf8 {
                    utf8_ck.feed_quad(q0.1, q1.1, q2.1, q3.1)
                } else {
                    u8x16_bitmask(v128_or(v128_or(q0.1, q1.1), v128_or(q2.1, q3.1))) != 0
                }
            } else {
                false
            };
            fold4_block([q0.0, q1.0, q2.0, q3.0], has_na)
        }
    }
    def_pub_scan!(safe scan_wasm, wasm_scan_sink_seeded);
    pub(crate) fn wasm_scan_sink_seeded<S: ScanSink>(
        bytes: &[u8],
        mut sink: S,
        carry: Carry,
        mut psc: u64,
        emit_sentinels: bool,
    ) {
        let check_utf8 = S::NEEDS_NON_ASCII && emit_sentinels;
        let mut utf8_ck = unsafe { crate::utf8::wasm::WasmUtf8Checker::new() };
        let (mut carry, mut at) = (carry, 0usize);
        let mut tok_em = ScalarTokEmitter;
        let mut has_na = false;
        while at + 64 <= bytes.len() {
            let p = unsafe { bytes.as_ptr().add(at) };
            let raw = unsafe {
                cls64_utf8(
                    p,
                    S::NEEDS_BRACES,
                    S::NEEDS_NON_ASCII,
                    check_utf8,
                    &mut utf8_ck,
                )
            };
            has_na |= raw.1;
            compute_and_emit(
                &mut sink,
                at,
                raw,
                !0u64,
                &mut carry,
                &mut psc,
                prefix_xor,
                &mut tok_em,
            );
            at += 64;
        }
        if at < bytes.len() {
            let (mut pad, rem) = ([b' '; 64], bytes.len() - at);
            unsafe {
                core::ptr::copy_nonoverlapping(bytes.as_ptr().add(at), pad.as_mut_ptr(), rem);
            }
            let raw = unsafe {
                cls64_utf8(
                    pad.as_ptr(),
                    S::NEEDS_BRACES,
                    S::NEEDS_NON_ASCII,
                    check_utf8,
                    &mut utf8_ck,
                )
            };
            has_na |= raw.1;
            compute_and_emit(
                &mut sink,
                at,
                raw,
                (1u64 << rem) - 1,
                &mut carry,
                &mut psc,
                prefix_xor,
                &mut tok_em,
            );
        }
        if S::NEEDS_NON_ASCII {
            sink.note_non_ascii(has_na);
            if check_utf8 {
                sink.note_utf8_validated(utf8_ck.finish_ok());
            }
        }
        sink.finish_with_sentinels(bytes.len(), carry.in_string, emit_sentinels);
    }
}
#[cfg(all(
    any(target_arch = "x86_64", target_arch = "x86"),
    target_feature = "sse2"
))]
#[target_feature(enable = "bmi1,bmi2,popcnt,lzcnt")]
pub(crate) unsafe fn extract_words_split32(words: &[u64], base_byte: u32, mut dst: *mut u32) {
    let mut idx = base_byte;
    for &w in words {
        if w != 0 {
            unsafe { write_indices_split32_ptr(&mut dst, idx, w) };
        }
        idx = idx.wrapping_add(64);
    }
}

pub(crate) unsafe fn extract_words_to_u32(
    words: &[u64],
    base_byte: u32,
    mut dst: *mut u32,
    chunk_count: usize,
) {
    if chunk_count == 0 {
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if crate::detect::avx512_json() {
        unsafe { extract_words_vbmi2(words, base_byte, dst, chunk_count) };
        return;
    }
    #[cfg(all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ))]
    if crate::detect::bmi2_popcnt() {
        unsafe { extract_words_split32(words, base_byte, dst) };
        return;
    }
    let mut idx = base_byte;
    for &w in words {
        let mut bits = w;
        while bits != 0 {
            unsafe {
                dst.write(idx + bits.trailing_zeros());
                dst = dst.add(1);
            }
            bits &= bits.wrapping_sub(1);
        }
        idx = idx.wrapping_add(64);
    }
}

pub(crate) use scan_step_pair128;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub use xwasm::scan_wasm;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(crate) use xwasm::wasm_scan_sink_seeded;
