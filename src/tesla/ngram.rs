// SPDX-License-Identifier: AGPL-3.0-only

//! 512-bit Diodic N-Gram signatures for zero-parse JSON document pruning.
crate::x86_sse2! { use crate::detect; }
use std::vec::Vec;
#[rustfmt::skip]
pub(crate) const RANK: [u8; 256] = [
    55, 52, 51, 50, 49, 48, 47, 46, 45, 103, 242, 66, 67, 229, 44, 43, 42, 41, 40, 39, 38, 37, 36,
    35, 34, 33, 56, 32, 31, 30, 29, 28, 255, 148, 164, 149, 136, 160, 155, 173, 221, 222, 134, 122,
    232, 202, 215, 224, 208, 220, 204, 187, 183, 179, 177, 168, 178, 200, 226, 195, 154, 184, 174,
    126, 120, 191, 157, 194, 170, 189, 162, 161, 150, 193, 142, 137, 171, 176, 185, 167, 186, 112,
    175, 192, 188, 156, 140, 143, 123, 133, 128, 147, 138, 146, 114, 223, 151, 249, 216, 238, 236,
    253, 227, 218, 230, 247, 135, 180, 241, 233, 246, 244, 231, 139, 245, 243, 251, 235, 201, 196,
    240, 214, 152, 182, 205, 181, 127, 27, 212, 211, 210, 213, 228, 197, 169, 159, 131, 172, 105,
    80, 98, 96, 97, 81, 207, 145, 116, 115, 144, 130, 153, 121, 107, 132, 109, 110, 124, 111, 82,
    108, 118, 141, 113, 129, 119, 125, 165, 117, 92, 106, 83, 72, 99, 93, 65, 79, 166, 237, 163,
    199, 190, 225, 209, 203, 198, 217, 219, 206, 234, 248, 158, 239, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255,
];
/// Noise 4-gram cost threshold (`255^4 = 4_228_250_625`).
pub const NOISE_THRESHOLD_COST: u64 = 3_800_000_000;
const REV_MUL: u64 = 0x517c_c1b7_2722_0a95;
const NGRAM_LUT: [u32; 256] = {
    let (mut t, mut i) = ([0u32; 256], 0usize);
    while i < 256 {
        let r = RANK[i] as u32;
        let dig = if i >= b'0' as usize && i <= b'9' as usize {
            1u32
        } else {
            0u32
        };
        t[i] = r
            | ((((i as u32) ^ (r << 4)) & 0x7F) << 8)
            | (((i as u32) ^ (r << 5)) << 15)
            | (dig << 28);
        i += 1;
    }
    t
};
#[inline(always)]
fn fwd_bit4_m(fm0: u32, fm1: u32, fm2: u32, fm3: u32) -> u32 {
    let s0 = (0x25 ^ fm0).wrapping_mul(0x33) & 0x7F;
    (((s0 ^ fm1).wrapping_mul(0x33) ^ fm2).wrapping_mul(0x33) ^ fm3).wrapping_mul(0x33) & 0x7F
}
#[inline(always)]
fn rev_bit4_m(rm0: u64, rm1: u64, rm2: u64, rm3: u64) -> u32 {
    let st = |h: u64, rm: u64| (h ^ rm).rotate_left(11).wrapping_mul(REV_MUL);
    (st(st(st(st(0x9e37_79b9_7f4a_7c15, rm3), rm2), rm1), rm0) & 0x7F) as u32
}
#[inline(always)]
fn unpack(l: u32) -> (u32, u32, u64, u32) {
    (
        l & 0xFF,
        (l >> 8) & 0x7F,
        u64::from((l >> 15) & 0x1FFF),
        l >> 28,
    )
}
/// 512-bit (64-byte cache-line-aligned) diodic n-gram signature.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct JsonSig512 {
    w: [u64; 8],
}
impl JsonSig512 {
    #[inline(always)]
    pub(crate) fn as_words(&self) -> &[u64; 8] {
        &self.w
    }
    #[inline(always)]
    pub fn insert_ngram(&mut self, gram: &[u8]) {
        if gram.len() < 4 {
            return;
        }
        let (r0, fm0, rm0, d0) = unpack(NGRAM_LUT[gram[0] as usize]);
        let (r1, fm1, rm1, d1) = unpack(NGRAM_LUT[gram[1] as usize]);
        let (r2, fm2, rm2, d2) = unpack(NGRAM_LUT[gram[2] as usize]);
        let (r3, fm3, rm3, d3) = unpack(NGRAM_LUT[gram[3] as usize]);
        if (r0 * r1) * (r2 * r3) > NOISE_THRESHOLD_COST as u32 {
            return;
        }
        let (h1, h2) = (
            fwd_bit4_m(fm0, fm1, fm2, fm3),
            rev_bit4_m(rm0, rm1, rm2, rm3),
        );
        let base = if (d0 | d1 | d2 | d3) != 0 { 4 } else { 0 };
        self.w[base + ((h1 >> 6) as usize)] |= 1u64 << (h1 & 63);
        self.w[base + 2 + ((h2 >> 6) as usize)] |= 1u64 << (h2 & 63);
    }
    pub const fn from_words(w: [u64; 8]) -> Self {
        Self { w }
    }
    pub const fn into_words(self) -> [u64; 8] {
        self.w
    }
    pub fn is_zero(&self) -> bool {
        self.w == [0; 8]
    }
    #[inline]
    pub fn contains_query(&self, q: &JsonSig512) -> bool {
        if self.w == [0; 8] {
            return true;
        }
        crate::dispatch_arch!(
            avx512f(true) => unsafe { x86::contains_avx512(&self.w, &q.w) },
            avx2(true) => unsafe { x86::contains_avx2(&self.w, &q.w) },
            sse(detect::sse4_1()) => unsafe { x86::contains_sse41(&self.w, &q.w) },
            neon(true) => neon_n::contains(&self.w, &q.w),
            wasm(true) => wasm_n::contains(&self.w, &q.w),
            scalar => (0..8).all(|i| (self.w[i] & q.w[i]) == q.w[i]),
        )
    }
    pub fn contains_any_query(&self, queries: &[JsonSig512]) -> bool {
        queries.is_empty() || self.is_zero() || queries.iter().any(|q| self.contains_query(q))
    }
    /// Exact count (`0..=512`) of signature bits set in `q` that are missing from `self`.
    /// Returns `0` when `self.is_zero()` (short/unindexed docs preserve zero false negatives).
    #[inline]
    pub fn missing_query_bits(&self, q: &JsonSig512) -> u32 {
        if self.w == [0; 8] {
            0
        } else {
            crate::bpath_prim::sig512_missing_bits_words(&self.w, &q.w)
        }
    }
    /// Error-tolerant / fuzzy signature containment (`missing_query_bits(q) <= max_missing_bits`).
    #[inline]
    pub fn contains_query_fuzzy(&self, q: &JsonSig512, max_missing_bits: u32) -> bool {
        if max_missing_bits == 0 {
            self.contains_query(q)
        } else {
            self.missing_query_bits(q) <= max_missing_bits
        }
    }
    #[inline]
    pub fn merge_or(&mut self, other: &Self) {
        for (a, &b) in self.w.iter_mut().zip(&other.w) {
            *a |= b;
        }
    }
}
#[inline(always)]
fn filter_active<'a, F: Fn(u32) -> &'a [u64; 8]>(
    mut active: Vec<u32>,
    sig_at: &F,
    mut keep_fn: impl FnMut(&[u64; 8]) -> bool,
) -> (Vec<u32>, usize) {
    let orig_len = active.len();
    let base = active.as_mut_ptr();
    let mut dst = base;
    let mut idx = 0usize;
    // 2-way software-pipelined, branchless in-place compaction (zero second `Vec` allocation).
    while idx + 2 <= orig_len {
        #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
        if idx + 6 < orig_len {
            unsafe {
                let pf = *base.add(idx + 6);
                crate::x86_arch::_mm_prefetch::<{ crate::x86_arch::_MM_HINT_T0 }>(
                    sig_at(pf).as_ptr() as *const i8,
                );
            }
        }
        unsafe {
            let i0 = *base.add(idx);
            let i1 = *base.add(idx + 1);
            let k0 = keep_fn(sig_at(i0));
            let k1 = keep_fn(sig_at(i1));
            *dst = i0;
            dst = dst.add(usize::from(k0));
            *dst = i1;
            dst = dst.add(usize::from(k1));
        }
        idx += 2;
    }
    if idx < orig_len {
        unsafe {
            let i0 = *base.add(idx);
            let k0 = keep_fn(sig_at(i0));
            *dst = i0;
            dst = dst.add(usize::from(k0));
        }
    }
    let kept = ((dst as usize) - (base as usize)) / core::mem::size_of::<u32>();
    active.truncate(kept);
    (active, orig_len - kept)
}
#[inline(always)]
fn filter_active_queries<'a, F: Fn(u32) -> &'a [u64; 8]>(
    active: Vec<u32>,
    queries: &[JsonSig512],
    sig_at: &F,
    mut contains_fn: impl FnMut(&[u64; 8], &[u64; 8]) -> bool,
) -> (Vec<u32>, usize) {
    filter_active(active, sig_at, |d| {
        *d == [0; 8] || queries.iter().any(|q| contains_fn(d, &q.w))
    })
}
crate::x86_sse2! {
mod x86 {
    use super::*;
    use crate::x86_arch::*;
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    #[inline]
    pub(super) unsafe fn contains_avx512(doc: &[u64; 8], q: &[u64; 8]) -> bool {
        unsafe {
            let m = _mm512_andnot_si512(_mm512_loadu_si512(doc.as_ptr() as _), _mm512_loadu_si512(q.as_ptr() as _));
            _mm512_test_epi64_mask(m, m) == 0
        }
    }
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(super) unsafe fn contains_avx2(doc: &[u64; 8], q: &[u64; 8]) -> bool {
        unsafe {
            let (dp, qp) = (doc.as_ptr() as *const __m256i, q.as_ptr() as *const __m256i);
            let m = _mm256_or_si256(_mm256_andnot_si256(_mm256_loadu_si256(dp), _mm256_loadu_si256(qp)), _mm256_andnot_si256(_mm256_loadu_si256(dp.add(1)), _mm256_loadu_si256(qp.add(1))));
            _mm256_testz_si256(m, m) == 1
        }
    }
    #[target_feature(enable = "sse4.1")]
    #[inline]
    pub(super) unsafe fn contains_sse41(doc: &[u64; 8], q: &[u64; 8]) -> bool {
        unsafe {
            let (dp, qp, mut m) = (doc.as_ptr() as *const __m128i, q.as_ptr() as *const __m128i, _mm_setzero_si128());
            for k in 0..4 { m = _mm_or_si128(m, _mm_andnot_si128(_mm_loadu_si128(dp.add(k)), _mm_loadu_si128(qp.add(k)))); }
            _mm_testz_si128(m, m) == 1
        }
    }
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,bmi1,lzcnt")]
    pub(super) unsafe fn prune_avx512<'a, F: Fn(u32) -> &'a [u64; 8]>(active: Vec<u32>, queries: &[JsonSig512], sig_at: F) -> (Vec<u32>, usize) {
        unsafe {
            if queries.len() == 1 {
                let q0 = _mm512_loadu_si512(queries[0].w.as_ptr() as _);
                return filter_active(active, &sig_at, |doc| {
                    let dv = _mm512_loadu_si512(doc.as_ptr() as _);
                    if _mm512_test_epi64_mask(dv, dv) == 0 {
                        return true;
                    }
                    let m = _mm512_andnot_si512(dv, q0);
                    _mm512_test_epi64_mask(m, m) == 0
                });
            }
            if queries.len() <= 8 && !queries.is_empty() {
                let mut qs = [_mm512_setzero_si512(); 8];
                for (i, q) in queries.iter().enumerate() {
                    qs[i] = _mm512_loadu_si512(q.w.as_ptr() as _);
                }
                let qn = queries.len();
                return filter_active(active, &sig_at, |doc| {
                    let dv = _mm512_loadu_si512(doc.as_ptr() as _);
                    if _mm512_test_epi64_mask(dv, dv) == 0 {
                        return true;
                    }
                    for qv in &qs[..qn] {
                        let m = _mm512_andnot_si512(dv, *qv);
                        if _mm512_test_epi64_mask(m, m) == 0 {
                            return true;
                        }
                    }
                    false
                });
            }
            filter_active(active, &sig_at, |doc| *doc == [0; 8] || queries.iter().any(|q| contains_avx512(doc, &q.w)))
        }
    }
    #[target_feature(enable = "avx2,bmi1,lzcnt")]
    pub(super) unsafe fn prune_avx2<'a, F: Fn(u32) -> &'a [u64; 8]>(active: Vec<u32>, queries: &[JsonSig512], sig_at: F) -> (Vec<u32>, usize) {
        unsafe {
            if queries.len() == 1 {
                let qp = queries[0].w.as_ptr() as *const __m256i;
                let (ql, qh) = (_mm256_loadu_si256(qp), _mm256_loadu_si256(qp.add(1)));
                return filter_active(active, &sig_at, |doc| {
                    let dp = doc.as_ptr() as *const __m256i;
                    let (dl, dh) = (_mm256_loadu_si256(dp), _mm256_loadu_si256(dp.add(1)));
                    let dz = _mm256_or_si256(dl, dh);
                    if _mm256_testz_si256(dz, dz) == 1 {
                        return true;
                    }
                    let m = _mm256_or_si256(_mm256_andnot_si256(dl, ql), _mm256_andnot_si256(dh, qh));
                    _mm256_testz_si256(m, m) == 1
                });
            }
            if queries.len() <= 8 && !queries.is_empty() {
                let z = _mm256_setzero_si256();
                let mut qs = [(z, z); 8];
                for (i, q) in queries.iter().enumerate() {
                    let qp = q.w.as_ptr() as *const __m256i;
                    qs[i] = (_mm256_loadu_si256(qp), _mm256_loadu_si256(qp.add(1)));
                }
                let qn = queries.len();
                return filter_active(active, &sig_at, |doc| {
                    let dp = doc.as_ptr() as *const __m256i;
                    let (dl, dh) = (_mm256_loadu_si256(dp), _mm256_loadu_si256(dp.add(1)));
                    let dz = _mm256_or_si256(dl, dh);
                    if _mm256_testz_si256(dz, dz) == 1 {
                        return true;
                    }
                    for &(ql, qh) in &qs[..qn] {
                        let m = _mm256_or_si256(_mm256_andnot_si256(dl, ql), _mm256_andnot_si256(dh, qh));
                        if _mm256_testz_si256(m, m) == 1 {
                            return true;
                        }
                    }
                    false
                });
            }
            filter_active(active, &sig_at, |doc| *doc == [0; 8] || queries.iter().any(|q| contains_avx2(doc, &q.w)))
        }
    }
    #[target_feature(enable = "sse4.1")]
    pub(super) unsafe fn prune_sse41<'a, F: Fn(u32) -> &'a [u64; 8]>(active: Vec<u32>, queries: &[JsonSig512], sig_at: F) -> (Vec<u32>, usize) {
        filter_active_queries(active, queries, &sig_at, |doc, q| unsafe { contains_sse41(doc, q) })
    }
}
}
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod neon_n {
    use core::arch::aarch64::*;
    #[inline]
    pub(super) fn contains(doc: &[u64; 8], q: &[u64; 8]) -> bool {
        unsafe {
            let (dp, qp, mut m) = (doc.as_ptr(), q.as_ptr(), vdupq_n_u64(0));
            for k in 0..4 {
                m = vorrq_u64(
                    m,
                    vbicq_u64(vld1q_u64(qp.add(k * 2)), vld1q_u64(dp.add(k * 2))),
                );
            }
            vmaxvq_u32(vreinterpretq_u32_u64(m)) == 0
        }
    }
}
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm_n {
    use core::arch::wasm32::*;
    #[inline]
    pub(super) fn contains(doc: &[u64; 8], q: &[u64; 8]) -> bool {
        unsafe {
            let (dp, qp, mut m) = (
                doc.as_ptr() as *const v128,
                q.as_ptr() as *const v128,
                u64x2_splat(0),
            );
            for k in 0..4 {
                m = v128_or(m, v128_andnot(v128_load(qp.add(k)), v128_load(dp.add(k))));
            }
            !v128_any_true(m)
        }
    }
}
/// Filter `active` indices by 512-bit query disjunction with runtime SIMD dispatch.
#[inline]
pub(crate) fn prune_active_sigs<'a, F: Fn(u32) -> &'a [u64; 8]>(
    active: Vec<u32>,
    queries: &[JsonSig512],
    sig_at: F,
) -> (Vec<u32>, usize) {
    if queries.is_empty() {
        return (active, 0);
    }
    crate::dispatch_arch!(
        avx512f(detect::bmi2_popcnt()) => unsafe { x86::prune_avx512(active, queries, sig_at) },
        avx2(detect::bmi2_popcnt()) => unsafe { x86::prune_avx2(active, queries, sig_at) },
        sse(detect::sse4_1()) => unsafe { x86::prune_sse41(active, queries, sig_at) },
        neon(true) => filter_active_queries(active, queries, &sig_at, neon_n::contains),
        wasm(true) => filter_active_queries(active, queries, &sig_at, wasm_n::contains),
        scalar => filter_active_queries(active, queries, &sig_at, |d, q| (0..8).all(|k| (d[k] & q[k]) == q[k])),
    )
}
/// Filter `active` indices by 512-bit query conjunction (`ALL` queries must be present) via a single merged signature.
#[inline]
pub(crate) fn prune_by_ngram_conj<'a, F: Fn(u32) -> &'a [u64; 8]>(
    active: Vec<u32>,
    queries: &[JsonSig512],
    sig_at: F,
) -> (Vec<u32>, usize) {
    if queries.is_empty() {
        return (active, 0);
    }
    let mut merged = queries[0];
    for q in &queries[1..] {
        merged.merge_or(q);
    }
    prune_active_sigs(active, core::slice::from_ref(&merged), sig_at)
}

/// Filter `active` indices keeping docs/blocks that match **at least `min_matched`** out of
/// `queries.len()` 512-bit query signatures, evaluating 64 candidate docs simultaneously via
/// `bpath-rs v0.5.0`'s vertical 4-to-3 Carry-Save Adder (`csa64_horizon_sieve`).
pub(crate) fn prune_by_ngram_quorum<'a, F: Fn(u32) -> &'a [u64; 8]>(
    mut active: Vec<u32>,
    queries: &[JsonSig512],
    min_matched: usize,
    sig_at: F,
) -> (Vec<u32>, usize) {
    if min_matched == 0 || queries.is_empty() {
        return (active, 0);
    }
    let m = queries.len();
    if min_matched > m {
        let pruned = active.len();
        active.clear();
        return (active, pruned);
    }
    if min_matched == 1 {
        return prune_active_sigs(active, queries, sig_at);
    }
    if min_matched == m {
        return prune_by_ngram_conj(active, queries, sig_at);
    }

    let max_misses = (m - min_matched) as u32;
    let orig_len = active.len();
    let mut miss_masks = std::vec![0u64; m];
    let mut write_pos = 0usize;
    let mut read_pos = 0usize;

    while read_pos < orig_len {
        let blk_len = (orig_len - read_pos).min(64);
        let lane_mask = if blk_len == 64 {
            u64::MAX
        } else {
            (1u64 << blk_len) - 1
        };
        let mut blk_ids = [0u32; 64];
        blk_ids[..blk_len].copy_from_slice(&active[read_pos..read_pos + blk_len]);

        let mut zero_docs = 0u64;
        for (lane, &doc_id) in blk_ids[..blk_len].iter().enumerate() {
            if *sig_at(doc_id) == [0; 8] {
                zero_docs |= 1u64 << lane;
            }
        }
        let non_zero_lanes = lane_mask & !zero_docs;
        let mut surv = zero_docs;
        if non_zero_lanes != 0 {
            for (qi, q) in queries.iter().enumerate() {
                let mut miss = 0u64;
                let mut rem = non_zero_lanes;
                while rem != 0 {
                    let lane = rem.trailing_zeros() as usize;
                    rem &= rem - 1;
                    let doc_sig = JsonSig512::from_words(*sig_at(blk_ids[lane]));
                    if !doc_sig.contains_query(q) {
                        miss |= 1u64 << lane;
                    }
                }
                miss_masks[qi] = miss;
            }
            surv |= crate::bpath_prim::csa64_horizon_sieve(&miss_masks, max_misses, non_zero_lanes);
        }
        while surv != 0 {
            let lane = surv.trailing_zeros() as usize;
            surv &= surv - 1;
            active[write_pos] = blk_ids[lane];
            write_pos += 1;
        }
        read_pos += blk_len;
    }
    active.truncate(write_pos);
    (active, orig_len - write_pos)
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx512f,avx512vpopcntdq")]
unsafe fn prune_fuzzy_avx512<'a, F: Fn(u32) -> &'a [u64; 8]>(
    active: Vec<u32>,
    query: &JsonSig512,
    max_missing_bits: u32,
    sig_at: F,
) -> (Vec<u32>, usize) {
    use crate::x86_arch::*;
    let q0 = unsafe { _mm512_loadu_si512(query.w.as_ptr().cast::<__m512i>()) };
    let cap = u64::from(max_missing_bits);
    filter_active(active, &sig_at, |doc| unsafe {
        let dv = _mm512_loadu_si512(doc.as_ptr().cast::<__m512i>());
        if _mm512_test_epi64_mask(dv, dv) == 0 {
            return true;
        }
        let miss = _mm512_reduce_add_epi64(_mm512_popcnt_epi64(_mm512_andnot_si512(dv, q0))) as u64;
        miss <= cap
    })
}

/// Filter `active` indices keeping docs/blocks missing **at most `max_missing_bits`** out of
/// `query`'s set 512-bit trigram positions (`0` = exact `contains_query`).
#[inline]
pub(crate) fn prune_by_ngram_fuzzy<'a, F: Fn(u32) -> &'a [u64; 8]>(
    active: Vec<u32>,
    query: &JsonSig512,
    max_missing_bits: u32,
    sig_at: F,
) -> (Vec<u32>, usize) {
    if query.is_zero() {
        return (active, 0);
    }
    if max_missing_bits == 0 {
        return prune_active_sigs(active, core::slice::from_ref(query), sig_at);
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if detect::avx512f() && detect::avx512vpopcntdq() {
        return unsafe { prune_fuzzy_avx512(active, query, max_missing_bits, sig_at) };
    }
    let qw = query.w;
    filter_active(active, &sig_at, |doc| {
        *doc == [0; 8] || crate::bpath_prim::sig512_missing_bits_words(doc, &qw) <= max_missing_bits
    })
}
/// Fused 512-bit signature and `(pure_ascii, no_escapes)` pass over raw JSON bytes.
#[inline]
pub(crate) fn build_sig512_with_flags(bytes: &[u8]) -> (JsonSig512, bool, bool) {
    if bytes.len() >= 19 {
        crate::dispatch_arch!(
            avx512f(detect::avx512dq_vl() && detect::avx512bw()) => unsafe { x86_build::build_sig512_avx512dq(bytes) },
            avx2(true) => unsafe { x86_build::build_sig512_avx2(bytes) },
            scalar => {}
        );
    }
    build_sig512_scalar(bytes)
}
#[inline]
fn build_sig512_scalar(bytes: &[u8]) -> (JsonSig512, bool, bool) {
    let (mut non_ascii, mut has_bs) = (0u8, false);
    if bytes.len() < 4 {
        for &b in bytes {
            non_ascii |= b;
            has_bs |= b == b'\\';
        }
        return (JsonSig512::default(), non_ascii < 0x80, !has_bs);
    }
    const THRESH32: u32 = NOISE_THRESHOLD_COST as u32;
    let [b0, b1, b2] = [bytes[0], bytes[1], bytes[2]];
    non_ascii |= b0 | b1 | b2;
    has_bs |= b0 == b'\\' || b1 == b'\\' || b2 == b'\\';
    let (r0, mut fm0, mut rm0, d0) = unpack(NGRAM_LUT[b0 as usize]);
    let (r1, mut fm1, mut rm1, d1) = unpack(NGRAM_LUT[b1 as usize]);
    let (mut r2, mut fm2, mut rm2, d2) = unpack(NGRAM_LUT[b2 as usize]);
    let (mut p01, mut p12, mut dmask) = (r0 * r1, r1 * r2, (d0 << 2) | (d1 << 1) | d2);
    let mut w = [0u64; 8];
    macro_rules! step_byte {
        ($b3:expr) => {{
            let b3 = $b3;
            non_ascii |= b3;
            has_bs |= b3 == b'\\';
            let (r3, fm3, rm3, d3) = unpack(NGRAM_LUT[b3 as usize]);
            let p23 = r2 * r3;
            dmask = ((dmask << 1) | d3) & 0xF;
            if p01 * p23 <= THRESH32 {
                let (fbit, rbit) = (
                    fwd_bit4_m(fm0, fm1, fm2, fm3) as usize,
                    rev_bit4_m(rm0, rm1, rm2, rm3) as usize,
                );
                let base = usize::from(dmask != 0) * 4;
                unsafe {
                    *w.get_unchecked_mut(base + (fbit >> 6)) |= 1u64 << (fbit & 63);
                    *w.get_unchecked_mut(base + 2 + (rbit >> 6)) |= 1u64 << (rbit & 63);
                }
            }
            (fm0, rm0, fm1, rm1, r2, fm2, rm2, p01, p12) =
                (fm1, rm1, fm2, rm2, r3, fm3, rm3, p12, p23);
        }};
    }
    let (quads, tail) = bytes[3..].as_chunks::<4>();
    for &[c0, c1, c2, c3] in quads {
        step_byte!(c0);
        step_byte!(c1);
        step_byte!(c2);
        step_byte!(c3);
    }
    for &b in tail {
        step_byte!(b);
    }
    (JsonSig512::from_words(w), non_ascii < 0x80, !has_bs)
}
crate::x86_sse2! {
mod x86_build {
    use super::*;
    use crate::x86_arch::*;

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512dq,avx512bw")]
    pub(super) unsafe fn build_sig512_avx512dq(bytes: &[u8]) -> (JsonSig512, bool, bool) {
        unsafe {
            let mut w = [0u64; 8];
            let (mut ascii_acc, mut bs_mask, n) = (0u8, false, bytes.len());
            let mut i = 0usize;
            if n >= 64 {
                let (mut na_v, k_bs) = (
                    _mm512_setzero_si512(),
                    _mm512_set1_epi8(b'\\' as i8),
                );
                let mut b_acc = 0u64;
                while i + 64 <= n {
                    let v = _mm512_loadu_si512(bytes.as_ptr().add(i) as _);
                    na_v = _mm512_or_si512(na_v, v);
                    b_acc |= _mm512_cmpeq_epi8_mask(v, k_bs);
                    i += 64;
                }
                ascii_acc |= if _mm512_movepi8_mask(na_v) != 0 { 0x80 } else { 0 };
                bs_mask |= b_acc != 0;
            }
            for &b in &bytes[i..] {
                ascii_acc |= b;
                bs_mask |= b == b'\\';
            }
            let pure_ascii = ascii_acc < 0x80;
            let no_escapes = !bs_mask;

            let thresh_v = _mm512_set1_epi64(NOISE_THRESHOLD_COST as i64);
            let seed_v = _mm512_set1_epi64(0x9e37_79b9_7f4a_7c15u64 as i64);
            let rev_mul_v = _mm512_set1_epi64(REV_MUL as i64);
            let mask_r = _mm512_set1_epi64(0xFF);
            let mask_fm = _mm512_set1_epi64(0x7F);
            let mask_rm = _mm512_set1_epi64(0x1FFF);
            let c25 = _mm512_set1_epi64(0x25);
            let c33 = _mm512_set1_epi64(0x33);

            macro_rules! step8_avx512 {
                ($lp:expr) => {{
                    let lp = $lp;
                    let l0 = _mm512_loadu_si512(lp as _);
                    let l1 = _mm512_loadu_si512(lp.add(1) as _);
                    let l2 = _mm512_loadu_si512(lp.add(2) as _);
                    let l3 = _mm512_loadu_si512(lp.add(3) as _);

                    let r0 = _mm512_and_si512(l0, mask_r);
                    let r1 = _mm512_and_si512(l1, mask_r);
                    let r2 = _mm512_and_si512(l2, mask_r);
                    let r3 = _mm512_and_si512(l3, mask_r);
                    let cost = _mm512_mullo_epi64(
                        _mm512_mullo_epi64(r0, r1),
                        _mm512_mullo_epi64(r2, r3),
                    );
                    let mut keep = !_mm512_cmpgt_epu64_mask(cost, thresh_v);
                    if keep != 0 {
                        let fm0 = _mm512_and_si512(_mm512_srli_epi64::<8>(l0), mask_fm);
                        let fm1 = _mm512_and_si512(_mm512_srli_epi64::<8>(l1), mask_fm);
                        let fm2 = _mm512_and_si512(_mm512_srli_epi64::<8>(l2), mask_fm);
                        let fm3 = _mm512_and_si512(_mm512_srli_epi64::<8>(l3), mask_fm);
                        let s0 = _mm512_and_si512(
                            _mm512_mullo_epi64(_mm512_xor_si512(c25, fm0), c33),
                            mask_fm,
                        );
                        let s1 = _mm512_mullo_epi64(_mm512_xor_si512(s0, fm1), c33);
                        let s2 = _mm512_mullo_epi64(_mm512_xor_si512(s1, fm2), c33);
                        let fbit_v = _mm512_and_si512(
                            _mm512_mullo_epi64(_mm512_xor_si512(s2, fm3), c33),
                            mask_fm,
                        );

                        let rm0 = _mm512_and_si512(_mm512_srli_epi64::<15>(l0), mask_rm);
                        let rm1 = _mm512_and_si512(_mm512_srli_epi64::<15>(l1), mask_rm);
                        let rm2 = _mm512_and_si512(_mm512_srli_epi64::<15>(l2), mask_rm);
                        let rm3 = _mm512_and_si512(_mm512_srli_epi64::<15>(l3), mask_rm);
                        let st = |h, rm| {
                            _mm512_mullo_epi64(
                                _mm512_rol_epi64::<11>(_mm512_xor_si512(h, rm)),
                                rev_mul_v,
                            )
                        };
                        let rbit_v = _mm512_and_si512(
                            st(st(st(st(seed_v, rm3), rm2), rm1), rm0),
                            mask_fm,
                        );

                        let dig_v = _mm512_srli_epi64::<28>(_mm512_or_si512(
                            _mm512_or_si512(l0, l1),
                            _mm512_or_si512(l2, l3),
                        ));
                        let mut fb = [0u64; 8];
                        let mut rb = [0u64; 8];
                        let mut db = [0u64; 8];
                        _mm512_storeu_si512(fb.as_mut_ptr() as _, fbit_v);
                        _mm512_storeu_si512(rb.as_mut_ptr() as _, rbit_v);
                        _mm512_storeu_si512(db.as_mut_ptr() as _, dig_v);
                        while keep != 0 {
                            let lane = keep.trailing_zeros() as usize;
                            let base = usize::from(db[lane] != 0) * 4;
                            let f = fb[lane] as usize;
                            let r = rb[lane] as usize;
                            *w.get_unchecked_mut(base + (f >> 6)) |= 1u64 << (f & 63);
                            *w.get_unchecked_mut(base + 2 + (r >> 6)) |= 1u64 << (r & 63);
                            keep &= keep - 1;
                        }
                    }
                }};
            }

            let mut idx = 0usize;
            if n >= 67 {
                let mut lbuf = [0u64; 67];
                for (k, slot) in lbuf[..3].iter_mut().enumerate() {
                    *slot = u64::from(*NGRAM_LUT.get_unchecked(*bytes.get_unchecked(k) as usize));
                }
                while idx + 67 <= n {
                    for k in 0..64usize {
                        *lbuf.get_unchecked_mut(3 + k) = u64::from(
                            *NGRAM_LUT.get_unchecked(*bytes.get_unchecked(idx + 3 + k) as usize),
                        );
                    }
                    let mut sub = 0usize;
                    while sub < 64 {
                        step8_avx512!(lbuf.as_ptr().add(sub));
                        sub += 8;
                    }
                    lbuf.copy_within(64..67, 0);
                    idx += 64;
                }
            }
            while idx + 11 <= n {
                let mut l = [0u64; 11];
                for (k, slot) in l.iter_mut().enumerate() {
                    *slot = u64::from(*NGRAM_LUT.get_unchecked(*bytes.get_unchecked(idx + k) as usize));
                }
                step8_avx512!(l.as_ptr());
                idx += 8;
            }
            for k in idx..=n - 4 {
                let mut g = JsonSig512 { w };
                g.insert_ngram(bytes.get_unchecked(k..k + 4));
                w = g.w;
            }
            (JsonSig512::from_words(w), pure_ascii, no_escapes)
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn build_sig512_avx2(bytes: &[u8]) -> (JsonSig512, bool, bool) {
        unsafe {
            let mut w = [0u64; 8];
            let (mut ascii_acc, mut bs_mask, n) = (0u8, false, bytes.len());
            let mut i = 0usize;
            if n >= 32 {
                let (mut na_v, mut bs_v, k_bs) = (
                    _mm256_setzero_si256(),
                    _mm256_setzero_si256(),
                    _mm256_set1_epi8(b'\\' as i8),
                );
                while i + 32 <= n {
                    let v = _mm256_loadu_si256(bytes.as_ptr().add(i) as _);
                    na_v = _mm256_or_si256(na_v, v);
                    bs_v = _mm256_or_si256(bs_v, _mm256_cmpeq_epi8(v, k_bs));
                    i += 32;
                }
                ascii_acc |= if _mm256_movemask_epi8(na_v) != 0 { 0x80 } else { 0 };
                bs_mask |= _mm256_movemask_epi8(bs_v) != 0;
            }
            for &b in &bytes[i..] {
                ascii_acc |= b;
                bs_mask |= b == b'\\';
            }
            let (pure_ascii, no_escapes) = (ascii_acc < 0x80, !bs_mask);

            let sign = _mm256_set1_epi32(i32::MIN);
            let thresh_flip = _mm256_xor_si256(_mm256_set1_epi32((NOISE_THRESHOLD_COST as u32).wrapping_add(1) as i32), sign);
            let mask_r = _mm256_set1_epi32(0xFF);
            let mask_fm = _mm256_set1_epi32(0x7F);
            let c25 = _mm256_set1_epi32(0x25);
            let c33 = _mm256_set1_epi32(0x33);

            let rm_mask64 = _mm256_set1_epi64x(0x1FFF);
            let seed64 = _mm256_set1_epi64x(0x9e37_79b9_7f4a_7c15u64 as i64);
            let mul_lo = _mm256_set1_epi32(REV_MUL as u32 as i32);
            let mul_hi = _mm256_set1_epi32((REV_MUL >> 32) as i32);
            let mul64 = |x| {
                let lo_lo = _mm256_mul_epu32(x, mul_lo);
                let hi_lo = _mm256_mul_epu32(_mm256_srli_epi64::<32>(x), mul_lo);
                let lo_hi = _mm256_mul_epu32(x, mul_hi);
                _mm256_add_epi64(lo_lo, _mm256_slli_epi64::<32>(_mm256_add_epi64(hi_lo, lo_hi)))
            };
            let st64 = |h, rm| {
                let t = _mm256_xor_si256(h, rm);
                let rot = _mm256_or_si256(_mm256_slli_epi64::<11>(t), _mm256_srli_epi64::<53>(t));
                mul64(rot)
            };

            macro_rules! step8_avx2 {
                ($lp:expr) => {{
                    let lp = $lp;
                    let l0 = _mm256_loadu_si256(lp as _);
                    let l1 = _mm256_loadu_si256(lp.add(1) as _);
                    let l2 = _mm256_loadu_si256(lp.add(2) as _);
                    let l3 = _mm256_loadu_si256(lp.add(3) as _);
                    let cost = _mm256_mullo_epi32(
                        _mm256_mullo_epi32(_mm256_and_si256(l0, mask_r), _mm256_and_si256(l1, mask_r)),
                        _mm256_mullo_epi32(_mm256_and_si256(l2, mask_r), _mm256_and_si256(l3, mask_r)),
                    );
                    let cmp = _mm256_cmpgt_epi32(thresh_flip, _mm256_xor_si256(cost, sign));
                    let mut keep = _mm256_movemask_ps(_mm256_castsi256_ps(cmp)) as u32;
                    if keep != 0 {
                        let s0 = _mm256_and_si256(_mm256_mullo_epi32(_mm256_xor_si256(c25, _mm256_and_si256(_mm256_srli_epi32::<8>(l0), mask_fm)), c33), mask_fm);
                        let s1 = _mm256_mullo_epi32(_mm256_xor_si256(s0, _mm256_and_si256(_mm256_srli_epi32::<8>(l1), mask_fm)), c33);
                        let s2 = _mm256_mullo_epi32(_mm256_xor_si256(s1, _mm256_and_si256(_mm256_srli_epi32::<8>(l2), mask_fm)), c33);
                        let fbit_v = _mm256_and_si256(_mm256_mullo_epi32(_mm256_xor_si256(s2, _mm256_and_si256(_mm256_srli_epi32::<8>(l3), mask_fm)), c33), mask_fm);
                        let dig_v = _mm256_srli_epi32::<28>(_mm256_or_si256(_mm256_or_si256(l0, l1), _mm256_or_si256(l2, l3)));
                        let mut fb = [0u32; 8];
                        let mut db = [0u32; 8];
                        _mm256_storeu_si256(fb.as_mut_ptr() as _, fbit_v);
                        _mm256_storeu_si256(db.as_mut_ptr() as _, dig_v);

                        let mut rb = [0u64; 8];
                        for half in 0..2usize {
                            if (keep & (0xF << (half * 4))) == 0 {
                                continue;
                            }
                            let off = half * 4;
                            let g = |o: usize| _mm256_and_si256(_mm256_srli_epi64::<15>(_mm256_cvtepu32_epi64(_mm_loadu_si128(lp.add(o) as _))), rm_mask64);
                            let rv = st64(st64(st64(st64(seed64, g(off + 3)), g(off + 2)), g(off + 1)), g(off));
                            _mm256_storeu_si256(rb.as_mut_ptr().add(off) as _, rv);
                        }
                        while keep != 0 {
                            let lane = keep.trailing_zeros() as usize;
                            let base = usize::from(db[lane] != 0) * 4;
                            let f = fb[lane] as usize;
                            let r = (rb[lane] & 0x7F) as usize;
                            *w.get_unchecked_mut(base + (f >> 6)) |= 1u64 << (f & 63);
                            *w.get_unchecked_mut(base + 2 + (r >> 6)) |= 1u64 << (r & 63);
                            keep &= keep - 1;
                        }
                    }
                }};
            }

            let mut idx = 0usize;
            if n >= 67 {
                let mut lbuf = [0u32; 67];
                for (k, slot) in lbuf[..3].iter_mut().enumerate() {
                    *slot = *NGRAM_LUT.get_unchecked(*bytes.get_unchecked(k) as usize);
                }
                while idx + 67 <= n {
                    for k in 0..64usize {
                        *lbuf.get_unchecked_mut(3 + k) =
                            *NGRAM_LUT.get_unchecked(*bytes.get_unchecked(idx + 3 + k) as usize);
                    }
                    let mut sub = 0usize;
                    while sub < 64 {
                        step8_avx2!(lbuf.as_ptr().add(sub));
                        sub += 8;
                    }
                    lbuf.copy_within(64..67, 0);
                    idx += 64;
                }
            }
            while idx + 11 <= n {
                let mut l = [0u32; 11];
                for (k, slot) in l.iter_mut().enumerate() {
                    *slot = *NGRAM_LUT.get_unchecked(*bytes.get_unchecked(idx + k) as usize);
                }
                step8_avx2!(l.as_ptr());
                idx += 8;
            }
            for k in idx..=n - 4 {
                let mut g = JsonSig512 { w };
                g.insert_ngram(bytes.get_unchecked(k..k + 4));
                w = g.w;
            }
            (JsonSig512::from_words(w), pure_ascii, no_escapes)
        }
    }
}
}
pub fn build_sig512(bytes: &[u8]) -> JsonSig512 {
    build_sig512_with_flags(bytes).0
}
pub fn build_query512(needle: &str) -> Option<JsonSig512> {
    if needle.len() < 4 {
        return None;
    }
    let sig = build_sig512(needle.as_bytes());
    (!sig.is_zero()).then_some(sig)
}
pub fn build_query512_any(needles: &[&str]) -> Option<Vec<JsonSig512>> {
    (!needles.is_empty())
        .then(|| needles.iter().map(|n| build_query512(n)).collect())
        .flatten()
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn build_sig512_sliding_matches_reference_windows() {
        let mut buf = Vec::with_capacity(260);
        for len in 0..=260usize {
            buf.clear();
            buf.extend((0..len).map(|i| {
                match i {
                    _ if i % 17 == 5 => b'\\',
                    _ if i % 29 == 3 => 0x80 | ((i as u8) & 0x3F),
                    _ => [b'"', b'0' + (i % 10) as u8, b':']
                        .get(i % 7)
                        .copied()
                        .unwrap_or(b'a' + (i % 26) as u8),
                }
            }));
            let mut want = JsonSig512::default();
            buf.windows(4).for_each(|w| want.insert_ngram(w));
            assert_eq!(
                build_sig512_with_flags(&buf),
                (want, buf.iter().all(|&b| b < 0x80), !buf.contains(&b'\\')),
                "len={len}"
            );
            assert_eq!(build_sig512(&buf), want);
        }
    }
    #[test]
    fn ngram_contains_agrees_across_simd_paths() {
        let (q_hit, q_miss) = (
            build_query512(r#""status":"error""#).unwrap(),
            build_query512(r#""status":"unknown""#).unwrap(),
        );
        let sig = build_sig512(br#"{"service":"payments-v2","status":"error","latency":4200}"#);
        assert!(sig.contains_query(&q_hit) && !sig.contains_query(&q_miss));
        #[cfg(all(
            any(target_arch = "x86_64", target_arch = "x86"),
            target_feature = "sse2"
        ))]
        {
            if detect::avx2() {
                assert!(unsafe {
                    x86::contains_avx2(&sig.w, &q_hit.w) && !x86::contains_avx2(&sig.w, &q_miss.w)
                });
            }
            if detect::sse4_1() {
                assert!(unsafe {
                    x86::contains_sse41(&sig.w, &q_hit.w) && !x86::contains_sse41(&sig.w, &q_miss.w)
                });
            }
        }
    }
    #[test]
    fn build_query512_any_and_contains_any_preserve_zero_false_negatives() {
        assert!(
            build_query512_any(&[]).is_none()
                && build_query512_any(&[r#""status":"error""#, "err"]).is_none()
        );
        let sigs = build_query512_any(&[r#""status":"error""#, r#""incident":"sev1""#]).unwrap();
        let (d0, d1, miss) = (
            build_sig512(br#"{"id":1,"status":"error"}"#),
            build_sig512(br#"{"id":2,"incident":"sev1"}"#),
            build_sig512(br#"{"id":3,"status":"ok","incident":"none"}"#),
        );
        assert!(
            sigs.len() == 2
                && d0.contains_any_query(&sigs)
                && d1.contains_any_query(&sigs)
                && !miss.contains_any_query(&sigs)
        );
        assert!(miss.contains_any_query(&[]) && JsonSig512::default().contains_any_query(&sigs));
    }
}
