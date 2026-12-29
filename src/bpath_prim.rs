// SPDX-License-Identifier: AGPL-3.0-only

//! Zero-dependency primitives distilled from `bpath` / `bpath-simd` v0.5:
//!
//! - [`GenStamp`]: $O(1)$-reset generation-stamped SoA array (`sparse_gen_equiv`, zero `O(n)` clears)
//! - [`GenPosTable`]: generation-stamped 64-bit SWAR `(epoch_u32 << 32) | pos_u32` dedup table
//! - [`fast_push`] / [`fast_extend_bytes`] / [`vec_reserve_cold`]: `#[cold]`-outlined slow-path vector growth
//! - [`SmallBuf`]: zero-allocation stack-resident small buffer (`LmVec` pattern) with heap spill
//! - [`f64_to_ord64`] / [`ord64_to_f64`] / [`pos_f64_to_ord64`] / [`ord64_to_pos_f64`] / [`f32_to_ord32`]: branchless IEEE-754 total-order bijections
//! - [`Heap4`]: SoA 4-ary min-heap with branchless 4-child tournament and register-cached Top-$K$ threshold
//! - [`Radix16`]: 16-ary monotone `u64` radix heap with `AVX-512VL/CD` 4-lane `_mm256_lzcnt_epi64` re-bucketing
//! - [`csa64_compress4`] / [`csa64_popcnt_words`] / [`sig512_hamming_words`] / [`fold_sig_gray64_words`]: hardware SIMD Carry-Save popcount & 512-bit signature kernels
//! - [`radix_sort_u64_u32`]: single-pass-histogram 8-bit $O(n)$ LSD radix sort with constant-byte skip
//! - [`SwarBucketArena`]: `Dial2`-style flat 64-bit SWAR `(next_u32 << 32) | payload_u32` bucket chains
//! - [`coalesce_extents_dag`]: exact $O(m)$ Monge shortest-path DAG coalescer for I/O extents
use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::vec;
use alloc::vec::Vec;
use core::mem::MaybeUninit;

/// Cold outlined grow helper for [`fast_push`].
#[cold]
#[inline(never)]
fn push_grow<T>(v: &mut Vec<T>, item: T) {
    v.reserve(v.len().max(16));
    v.push(item);
}

/// Fast-path `Vec::push` with `#[cold] #[inline(never)]` slow growth (`bpath-rs v0.2` pattern),
/// keeping hot inner loops free of allocator/realloc prologue clutter.
#[inline(always)]
#[allow(dead_code)]
pub(crate) fn fast_push<T>(v: &mut Vec<T>, item: T) {
    let len = v.len();
    if len < v.capacity() {
        // SAFETY: `len < v.capacity()`, so `as_mut_ptr().add(len)` is valid for writes.
        unsafe {
            v.as_mut_ptr().add(len).write(item);
            v.set_len(len + 1);
        }
    } else {
        push_grow(v, item);
    }
}

/// Cold outlined `Vec::reserve` helper so hot `#[inline(always)]` functions never inline
/// capacity growth / panic paths.
#[cold]
#[inline(never)]
#[allow(dead_code)]
pub(crate) fn vec_reserve_cold<T>(v: &mut Vec<T>, additional: usize) {
    v.reserve(additional);
}

/// Cold outlined grow+extend helper for [`fast_extend_bytes`].
#[cold]
#[inline(never)]
fn extend_bytes_grow(v: &mut Vec<u8>, src: &[u8]) {
    v.reserve(src.len().max(v.len().min(4096)));
    v.extend_from_slice(src);
}

/// Fast-path `Vec<u8>::extend_from_slice` with `#[cold]`-outlined slow growth.
#[inline(always)]
#[allow(dead_code)]
pub(crate) fn fast_extend_bytes(v: &mut Vec<u8>, src: &[u8]) {
    let len = v.len();
    let n = src.len();
    if v.capacity() - len >= n {
        // SAFETY: `v.capacity() - len >= n`, non-overlapping because `v` is `&mut` and `src` is `&`.
        unsafe {
            core::ptr::copy_nonoverlapping(src.as_ptr(), v.as_mut_ptr().add(len), n);
            v.set_len(len + n);
        }
    } else {
        extend_bytes_grow(v, src);
    }
}

/// Zero-allocation stack-resident small buffer with automatic heap spill (`bpath-rs v0.2` `LmVec`
/// pattern) for short per-query/per-batch slices (`<= N` elements).
#[allow(dead_code)]
pub(crate) enum SmallBuf<T, const N: usize> {
    Stack {
        buf: [MaybeUninit<T>; N],
        len: usize,
    },
    Heap(Vec<T>),
}

#[allow(dead_code)]
impl<T, const N: usize> SmallBuf<T, N> {
    #[inline(always)]
    pub(crate) fn new() -> Self {
        Self::Stack {
            buf: [const { MaybeUninit::uninit() }; N],
            len: 0,
        }
    }

    #[inline(always)]
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Stack { len, .. } => *len,
            Self::Heap(v) => v.len(),
        }
    }

    #[inline(always)]
    pub(crate) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline(always)]
    pub(crate) fn as_slice(&self) -> &[T] {
        match self {
            Self::Stack { buf, len } => unsafe {
                core::slice::from_raw_parts(buf.as_ptr() as *const T, *len)
            },
            Self::Heap(v) => v.as_slice(),
        }
    }

    #[inline(always)]
    pub(crate) fn as_mut_slice(&mut self) -> &mut [T] {
        match self {
            Self::Stack { buf, len } => unsafe {
                core::slice::from_raw_parts_mut(buf.as_mut_ptr() as *mut T, *len)
            },
            Self::Heap(v) => v.as_mut_slice(),
        }
    }

    #[cold]
    #[inline(never)]
    fn spill_and_push(&mut self, item: T) {
        let mut v = Vec::with_capacity((N * 2).max(16));
        if let Self::Stack { buf, len } = self {
            let n = *len;
            *len = 0;
            // SAFETY: `0..n` are initialized; moving them into `v` and setting `len = 0` prevents double-drop.
            unsafe {
                core::ptr::copy_nonoverlapping(buf.as_ptr() as *const T, v.as_mut_ptr(), n);
                v.set_len(n);
            }
        }
        v.push(item);
        *self = Self::Heap(v);
    }

    #[inline(always)]
    pub(crate) fn push(&mut self, item: T) {
        match self {
            Self::Stack { buf, len } => {
                if *len < N {
                    // SAFETY: `*len < N`.
                    unsafe { buf.get_unchecked_mut(*len).write(item) };
                    *len += 1;
                } else {
                    self.spill_and_push(item);
                }
            }
            Self::Heap(v) => fast_push(v, item),
        }
    }

    #[inline(always)]
    pub(crate) fn pop(&mut self) -> Option<T> {
        match self {
            Self::Stack { buf, len } => {
                if *len == 0 {
                    None
                } else {
                    *len -= 1;
                    // SAFETY: `*len` was initialized and is no longer counted in `len`.
                    Some(unsafe { buf.get_unchecked(*len).assume_init_read() })
                }
            }
            Self::Heap(v) => v.pop(),
        }
    }

    #[inline(always)]
    pub(crate) fn clear(&mut self) {
        match self {
            Self::Stack { buf, len } => {
                let n = *len;
                *len = 0;
                if core::mem::needs_drop::<T>() {
                    for slot in &mut buf[..n] {
                        unsafe { slot.assume_init_drop() };
                    }
                }
            }
            Self::Heap(v) => v.clear(),
        }
    }

    #[inline]
    pub(crate) fn into_vec(mut self) -> Vec<T> {
        match &mut self {
            Self::Heap(v) => core::mem::take(v),
            Self::Stack { buf, len } => {
                let n = *len;
                *len = 0;
                let mut v = Vec::with_capacity(n);
                // SAFETY: `0..n` are initialized; setting `len = 0` prevents `Drop` from dropping them twice.
                unsafe {
                    core::ptr::copy_nonoverlapping(buf.as_ptr() as *const T, v.as_mut_ptr(), n);
                    v.set_len(n);
                }
                v
            }
        }
    }
}

impl<T, const N: usize> Default for SmallBuf<T, N> {
    #[inline(always)]
    fn default() -> Self {
        Self::new()
    }
}

impl<T, const N: usize> Drop for SmallBuf<T, N> {
    #[inline]
    fn drop(&mut self) {
        if let Self::Stack { buf, len } = self {
            let n = *len;
            *len = 0;
            if core::mem::needs_drop::<T>() {
                for slot in &mut buf[..n] {
                    unsafe { slot.assume_init_drop() };
                }
            }
        }
    }
}

impl<T, const N: usize> core::ops::Deref for SmallBuf<T, N> {
    type Target = [T];
    #[inline(always)]
    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T, const N: usize> core::ops::DerefMut for SmallBuf<T, N> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

impl<'a, T, const N: usize> IntoIterator for &'a SmallBuf<T, N> {
    type Item = &'a T;
    type IntoIter = core::slice::Iter<'a, T>;
    #[inline(always)]
    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

/// Fast total-order key for non-negative finite IEEE-754 doubles (`>= 0.0`), canonicalizing `-0.0`.
#[inline(always)]
#[allow(dead_code)]
pub(crate) fn pos_f64_to_ord64(x: f64) -> u64 {
    (x + 0.0).to_bits()
}

/// Inverse of [`pos_f64_to_ord64`] for non-negative IEEE-754 doubles.
#[inline(always)]
#[allow(dead_code)]
pub(crate) fn ord64_to_pos_f64(k: u64) -> f64 {
    f64::from_bits(k)
}

/// Branchless SWAR IEEE-754 total-order bijection (`f32 -> u32`) for finite signed floats.
#[inline(always)]
#[allow(dead_code)]
pub(crate) fn f32_to_ord32(x: f32) -> u32 {
    let u = (x + 0.0).to_bits();
    u ^ (((u as i32) >> 31) as u32 | (1u32 << 31))
}

/// Inverse of [`f32_to_ord32`].
#[inline(always)]
#[allow(dead_code)]
pub(crate) fn ord32_to_f32(o: u32) -> f32 {
    f32::from_bits(o ^ (((!(o as i32)) >> 31) as u32 | (1u32 << 31)))
}

/// $O(1)$-reset generation-stamped sparse array (`bpath::Workspace::GenStamp`).
///
/// Packs 16 vertex/key stamps per 64-byte cache line and resets in 1 cycle (`cur += 1`)
/// without `O(n)` `memset` except once every $2^{32} - 1$ epochs.
#[derive(Clone, Debug, Default)]
pub(crate) struct GenStamp {
    stamp: Vec<u32>,
    cur: u32,
}

impl GenStamp {
    #[inline]
    pub(crate) fn next_epoch(&mut self, min_len: usize) -> u32 {
        if self.stamp.len() < min_len {
            self.stamp.resize(min_len, 0);
        }
        self.cur = self.cur.wrapping_add(1);
        if self.cur == 0 {
            self.stamp.fill(0);
            self.cur = 1;
        }
        self.cur
    }

    /// Ensure capacity for `idx`, returning `true` if `idx` was already marked in `epoch`.
    #[inline(always)]
    pub(crate) fn mark_and_check(&mut self, idx: usize, epoch: u32) -> bool {
        if idx >= self.stamp.len() {
            let new_len = (idx + 1).next_power_of_two().max(64);
            self.stamp.resize(new_len, 0);
        }
        let slot = unsafe { self.stamp.get_unchecked_mut(idx) };
        let seen = *slot == epoch;
        *slot = epoch;
        seen
    }

    /// Unchecked variant of [`GenStamp::mark_and_check`] when `idx < min_len` passed to [`GenStamp::next_epoch`].
    #[inline(always)]
    #[allow(dead_code)]
    pub(crate) unsafe fn mark_and_check_unchecked(&mut self, idx: usize, epoch: u32) -> bool {
        let slot = unsafe { self.stamp.get_unchecked_mut(idx) };
        let seen = *slot == epoch;
        *slot = epoch;
        seen
    }
}

/// Generation-stamped 64-bit SWAR table `(epoch_u32 << 32) | pos_u32` for $O(1)$-reset
/// in-place deduplication without `O(cap)` `memset` per object.
#[derive(Clone, Debug, Default)]
pub(crate) struct GenPosTable {
    entries: Vec<u64>,
    cur: u32,
}

impl GenPosTable {
    #[inline]
    pub(crate) fn begin(&mut self, cap_pow2: usize) -> u32 {
        debug_assert!(cap_pow2.is_power_of_two());
        if self.entries.len() < cap_pow2 {
            self.entries.resize(cap_pow2, 0);
        }
        self.cur = self.cur.wrapping_add(1);
        if self.cur == 0 {
            self.entries.fill(0);
            self.cur = 1;
        }
        self.cur
    }

    #[inline(always)]
    pub(crate) fn entries_mut(&mut self) -> &mut [u64] {
        &mut self.entries
    }
}

/// Branchless SWAR IEEE-754 total-order bijection (`f64 -> u64`) for finite signed floats.
/// Canonicalizes `-0.0` to `+0.0` and preserves strict `<` across `(-inf, +inf)`.
#[inline(always)]
#[allow(dead_code)]
pub(crate) fn f64_to_ord64(x: f64) -> u64 {
    let u = (x + 0.0).to_bits();
    u ^ (((u as i64) >> 63) as u64 | (1u64 << 63))
}

/// Inverse of [`f64_to_ord64`].
#[inline(always)]
#[allow(dead_code)]
pub(crate) fn ord64_to_f64(o: u64) -> f64 {
    f64::from_bits(o ^ (((!(o as i64)) >> 63) as u64 | (1u64 << 63)))
}

/// Canonical `u64` key for signed `i64` preserving strict `<` as unsigned `u64`.
#[inline(always)]
#[allow(dead_code)]
pub(crate) const fn i64_to_ord64(x: i64) -> u64 {
    (x as u64) ^ (1u64 << 63)
}

/// Inverse of [`i64_to_ord64`].
#[inline(always)]
#[allow(dead_code)]
pub(crate) const fn ord64_to_i64(o: u64) -> i64 {
    (o ^ (1u64 << 63)) as i64
}

/// `Dial2`-style flat 64-bit SWAR linked-list arena `(next_u32 << 32) | payload_u32`.
///
/// Groups arbitrary `u32` payloads into `num_buckets` chains in a single contiguous `Vec<u64>`,
/// eliminating per-bucket `Vec` heap allocations and enabling $O(E)$ bucket distribution.
#[derive(Clone, Debug, Default)]
#[allow(dead_code)]
pub(crate) struct SwarBucketArena {
    heads: Vec<u32>,
    tails: Vec<u32>,
    /// Packed `(next_u32 << 32) | payload_u32`; slot 0 is NIL sentinel.
    nodes: Vec<u64>,
}

#[allow(dead_code)]
impl SwarBucketArena {
    pub(crate) fn with_buckets(num_buckets: usize, expected_items: usize) -> Self {
        let mut nodes = Vec::with_capacity(expected_items.saturating_add(1));
        nodes.push(0); // NIL sentinel
        Self {
            heads: vec![0u32; num_buckets],
            tails: vec![0u32; num_buckets],
            nodes,
        }
    }

    /// Ensure bucket `b` exists and append `payload` in FIFO order ($O(1)$ amortized).
    #[inline(always)]
    pub(crate) fn push_fifo(&mut self, b: usize, payload: u32) {
        if b >= self.heads.len() {
            let new_len = b + 1;
            self.heads.resize(new_len, 0);
            self.tails.resize(new_len, 0);
        }
        let id = self.nodes.len() as u32;
        fast_push(&mut self.nodes, u64::from(payload));
        let tail = unsafe { *self.tails.get_unchecked(b) };
        if tail == 0 {
            unsafe {
                *self.heads.get_unchecked_mut(b) = id;
                *self.tails.get_unchecked_mut(b) = id;
            }
        } else {
            unsafe {
                let prev = self.nodes.get_unchecked_mut(tail as usize);
                *prev = (*prev & 0xFFFF_FFFF) | (u64::from(id) << 32);
                *self.tails.get_unchecked_mut(b) = id;
            }
        }
    }

    #[inline(always)]
    pub(crate) fn iter_bucket(&self, b: usize) -> SwarBucketIter<'_> {
        let cur = self.heads.get(b).copied().unwrap_or(0);
        SwarBucketIter {
            nodes: &self.nodes,
            cur,
        }
    }

    #[inline(always)]
    pub(crate) fn is_bucket_empty(&self, b: usize) -> bool {
        self.heads.get(b).copied().unwrap_or(0) == 0
    }
}

#[allow(dead_code)]
pub(crate) struct SwarBucketIter<'a> {
    nodes: &'a [u64],
    cur: u32,
}

impl Iterator for SwarBucketIter<'_> {
    type Item = u32;

    #[inline(always)]
    fn next(&mut self) -> Option<u32> {
        if self.cur == 0 {
            return None;
        }
        let w = unsafe { *self.nodes.get_unchecked(self.cur as usize) };
        self.cur = (w >> 32) as u32;
        Some(w as u32)
    }
}

/// SoA 4-ary comparison min-heap (`bpath::queue::Heap4`) over `u64` ordered keys
/// with 1-load AVX2/AVX-512/SSE2/NEON/SWAR 4-child minimum selection.
#[derive(Clone, Debug, Default)]
#[allow(dead_code)]
pub(crate) struct Heap4<V: Copy> {
    keys: Vec<u64>,
    vals: Vec<V>,
}

#[allow(dead_code)]
impl<V: Copy> Heap4<V> {
    pub(crate) fn with_capacity(cap: usize) -> Self {
        Self {
            keys: Vec::with_capacity(cap),
            vals: Vec::with_capacity(cap),
        }
    }

    #[inline(always)]
    pub(crate) fn clear(&mut self) {
        self.keys.clear();
        self.vals.clear();
    }

    #[inline(always)]
    pub(crate) fn len(&self) -> usize {
        self.keys.len()
    }

    #[inline(always)]
    pub(crate) fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    #[inline(always)]
    pub(crate) fn peek(&self) -> Option<(u64, V)> {
        (!self.keys.is_empty())
            .then(|| unsafe { (*self.keys.get_unchecked(0), *self.vals.get_unchecked(0)) })
    }

    #[inline(always)]
    pub(crate) fn peek_min_key(&self) -> Option<u64> {
        (!self.keys.is_empty()).then(|| unsafe { *self.keys.get_unchecked(0) })
    }

    #[inline(always)]
    pub(crate) unsafe fn peek_min_key_unchecked(&self) -> u64 {
        debug_assert!(!self.keys.is_empty());
        unsafe { *self.keys.get_unchecked(0) }
    }

    #[inline(always)]
    pub(crate) fn push(&mut self, key: u64, val: V) {
        let mut idx = self.keys.len();
        self.keys.push(key);
        self.vals.push(val);
        unsafe {
            while idx > 0 {
                let p = (idx - 1) >> 2;
                let pk = *self.keys.get_unchecked(p);
                if pk <= key {
                    break;
                }
                *self.keys.get_unchecked_mut(idx) = pk;
                *self.vals.get_unchecked_mut(idx) = *self.vals.get_unchecked(p);
                idx = p;
            }
            *self.keys.get_unchecked_mut(idx) = key;
            *self.vals.get_unchecked_mut(idx) = val;
        }
    }

    /// Replace the root (minimum) with `(key, val)` and sift down in one pass (Top-$K$ hot path).
    #[inline(always)]
    pub(crate) fn replace_root(&mut self, key: u64, val: V) {
        debug_assert!(!self.keys.is_empty());
        unsafe {
            self.sift_down(0, key, val);
        }
    }

    #[inline(always)]
    pub(crate) fn pop(&mut self) -> Option<(u64, V)> {
        if self.keys.is_empty() {
            return None;
        }
        unsafe {
            let min_k = *self.keys.get_unchecked(0);
            let min_v = *self.vals.get_unchecked(0);
            let last_k = self.keys.pop().unwrap_unchecked();
            let last_v = self.vals.pop().unwrap_unchecked();
            if !self.keys.is_empty() {
                self.sift_down(0, last_k, last_v);
            }
            Some((min_k, min_v))
        }
    }

    #[inline(always)]
    unsafe fn sift_down(&mut self, mut idx: usize, key: u64, val: V) {
        let nlen = self.keys.len();
        let kp = self.keys.as_mut_ptr();
        let vp = self.vals.as_mut_ptr();
        unsafe {
            while (idx << 2) + 1 < nlen {
                let c1 = (idx << 2) + 1;
                let (best, best_k) = if c1 + 3 < nlen {
                    min4_u64(kp.add(c1), c1)
                } else {
                    let mut b = c1;
                    let mut bk = *kp.add(c1);
                    let mut j = c1 + 1;
                    while j < nlen {
                        let ck = *kp.add(j);
                        if ck < bk {
                            bk = ck;
                            b = j;
                        }
                        j += 1;
                    }
                    (b, bk)
                };
                if key <= best_k {
                    break;
                }
                *kp.add(idx) = best_k;
                *vp.add(idx) = *vp.add(best);
                idx = best;
            }
            *kp.add(idx) = key;
            *vp.add(idx) = val;
        }
    }

    /// Push into a bounded Top-$K$ max-keeping min-heap (retains the $K$ largest `u64` keys).
    #[inline(always)]
    pub(crate) fn push_top_k(&mut self, k: usize, key: u64, val: V) {
        if k == 0 {
            return;
        }
        if self.keys.len() < k {
            self.push(key, val);
        } else if key > unsafe { *self.keys.get_unchecked(0) } {
            self.replace_root(key, val);
        }
    }

    /// Register-cached threshold Top-$K$ push: avoids dereferencing `self.keys[0]` on rejected
    /// keys once `self.len() == k` (or whenever an optional lower bound `floor` is active).
    #[inline(always)]
    pub(crate) fn push_top_k_with_floor(
        &mut self,
        k: usize,
        has_floor: &mut bool,
        floor: &mut u64,
        key: u64,
        val: V,
    ) {
        if *has_floor && key <= *floor {
            return;
        }
        if self.keys.len() < k {
            if k == 0 {
                return;
            }
            self.push(key, val);
            if self.keys.len() == k {
                let root = unsafe { *self.keys.get_unchecked(0) };
                if !*has_floor || root > *floor {
                    *floor = root;
                    *has_floor = true;
                }
            }
        } else {
            self.replace_root(key, val);
            let root = unsafe { *self.keys.get_unchecked(0) };
            if !*has_floor || root > *floor {
                *floor = root;
                *has_floor = true;
            }
        }
    }
}

#[inline(always)]
#[allow(dead_code)]
unsafe fn min4_u64(ptr: *const u64, c1: usize) -> (usize, u64) {
    // Branchless 2-level tournament (3 cmov pairs, zero GP->XMM domain crossing).
    unsafe {
        let (d0, d1, d2, d3) = (*ptr, *ptr.add(1), *ptr.add(2), *ptr.add(3));
        let lt01 = usize::from(d1 < d0);
        let b01 = c1 + lt01;
        let m01 = if d1 < d0 { d1 } else { d0 };
        let lt23 = usize::from(d3 < d2);
        let b23 = c1 + 2 + lt23;
        let m23 = if d3 < d2 { d3 } else { d2 };
        if m23 < m01 { (b23, m23) } else { (b01, m01) }
    }
}

// ============================================================================
// bpath-rs v0.5.0: 16-Ary Monotone IEEE-754 Radix Heap (`Radix16`)
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct RadixEnt {
    key: u64,
    v: u32,
}

/// 16-ary 256-bucket monotone `u64` radix heap (`bpath-simd v0.5.0` `queue::Radix16`) with
/// 256-bit `AVX-512VL/CD` 4-lane `_mm256_lzcnt_epi64` re-bucketing and 4-way unrolled live filter.
#[allow(dead_code)]
pub(crate) struct Radix16 {
    pub(crate) last: u64,
    occ: [u64; 4],
    b0: Vec<RadixEnt>,
    buckets: Box<[Vec<RadixEnt>; 256]>,
}

impl Default for Radix16 {
    fn default() -> Self {
        let v: Vec<Vec<RadixEnt>> = (0..256).map(|_| Vec::new()).collect();
        let buckets = v
            .into_boxed_slice()
            .try_into()
            .unwrap_or_else(|_| unreachable!());
        Self {
            last: 0,
            occ: [0; 4],
            b0: Vec::new(),
            buckets,
        }
    }
}

#[allow(dead_code)]
impl Radix16 {
    #[inline]
    pub(crate) fn clear(&mut self, init_last: u64) {
        self.b0.clear();
        for w in 0..4 {
            let mut m = self.occ[w];
            self.occ[w] = 0;
            while m != 0 {
                let bit = m.trailing_zeros() as usize;
                m &= m - 1;
                self.buckets[(w << 6) | bit].clear();
            }
        }
        self.last = init_last;
    }

    #[inline(always)]
    pub(crate) fn push(&mut self, key: u64, v: u32) {
        debug_assert!(key >= self.last);
        let e = RadixEnt { key, v };
        if key == self.last {
            fast_push(&mut self.b0, e);
            return;
        }
        let bsr = 63 - (key ^ self.last).leading_zeros();
        let lvl = ((bsr >> 2) as usize) & 15;
        let dig = ((key >> (lvl << 2)) & 0xF) as usize;
        let bidx = (lvl << 4) | dig;
        unsafe {
            *self.occ.get_unchecked_mut(bidx >> 6) |= 1u64 << (bidx & 63);
            fast_push(self.buckets.get_unchecked_mut(bidx), e);
        }
    }

    #[inline(always)]
    fn pop_next_bucket_idx(&mut self) -> Option<usize> {
        for (w, occ) in self.occ.iter_mut().enumerate() {
            if *occ != 0 {
                let b = occ.trailing_zeros() as usize;
                *occ &= *occ - 1;
                return Some((w << 6) | b);
            }
        }
        None
    }

    #[inline(always)]
    pub(crate) fn pop_unsettled(
        &mut self,
        mut is_unsettled: impl FnMut(u32) -> bool,
    ) -> Option<(u64, u32)> {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        if crate::detect::avx512cd_vl() {
            // SAFETY: `avx512cd_vl()` verifies `AVX2 + AVX-512F + AVX-512VL + AVX-512CD` + OS ZMM state.
            return unsafe { self.pop_if_avx512cd(|_, v| is_unsettled(v)) };
        }
        self.pop_if_portable(|_, v| is_unsettled(v))
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    #[target_feature(enable = "avx2,avx512f,avx512vl,avx512cd,bmi1,bmi2,lzcnt")]
    #[inline]
    pub(crate) unsafe fn pop_unsettled_avx512cd(
        &mut self,
        mut is_unsettled: impl FnMut(u32) -> bool,
    ) -> Option<(u64, u32)> {
        unsafe { self.pop_if_avx512cd(|_, v| is_unsettled(v)) }
    }

    #[inline(always)]
    pub(crate) fn pop_live(
        &mut self,
        mut cur_key_of: impl FnMut(u32) -> u64,
    ) -> Option<(u64, u32)> {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        if crate::detect::avx512cd_vl() {
            // SAFETY: `avx512cd_vl()` verifies `AVX2 + AVX-512F + AVX-512VL + AVX-512CD` + OS ZMM state.
            return unsafe { self.pop_if_avx512cd(|k, v| k == cur_key_of(v)) };
        }
        self.pop_if_portable(|k, v| k == cur_key_of(v))
    }

    #[inline(always)]
    fn pop_if_portable(&mut self, mut keep: impl FnMut(u64, u32) -> bool) -> Option<(u64, u32)> {
        while let Some(e) = self.b0.pop() {
            if keep(e.key, e.v) {
                return Some((e.key, e.v));
            }
        }
        while let Some(bidx) = self.pop_next_bucket_idx() {
            let len = unsafe { self.buckets.get_unchecked(bidx).len() };
            if len == 0 {
                continue;
            }
            if len == 1 {
                let e = unsafe {
                    self.buckets
                        .get_unchecked_mut(bidx)
                        .pop()
                        .unwrap_unchecked()
                };
                if keep(e.key, e.v) {
                    self.last = e.key;
                    return Some((e.key, e.v));
                }
                continue;
            }
            let (min_k, max_k, min_idx, live) =
                unsafe { self.compact_bucket(bidx, len, &mut keep) };
            if live == 0 {
                continue;
            }
            self.last = min_k;
            let chosen_v = unsafe { (*self.buckets.get_unchecked(bidx).as_ptr().add(min_idx)).v };
            if live > 1 {
                let rem = live - 1;
                unsafe {
                    let ptr = self.buckets.get_unchecked_mut(bidx).as_mut_ptr();
                    *ptr.add(min_idx) = *ptr.add(rem);
                    if min_k == max_k {
                        self.b0
                            .extend_from_slice(core::slice::from_raw_parts(ptr, rem));
                    } else {
                        for j in 0..rem {
                            let e = *ptr.add(j);
                            if e.key == min_k {
                                fast_push(&mut self.b0, e);
                            } else {
                                let bsr = 63 - (e.key ^ min_k).leading_zeros();
                                let lvl = ((bsr >> 2) as usize) & 15;
                                let dig = ((e.key >> (lvl << 2)) & 0xF) as usize;
                                let nb = (lvl << 4) | dig;
                                *self.occ.get_unchecked_mut(nb >> 6) |= 1u64 << (nb & 63);
                                fast_push(self.buckets.get_unchecked_mut(nb), e);
                            }
                        }
                    }
                }
            }
            return Some((min_k, chosen_v));
        }
        None
    }

    #[inline(always)]
    unsafe fn compact_bucket(
        &mut self,
        bidx: usize,
        len: usize,
        keep: &mut impl FnMut(u64, u32) -> bool,
    ) -> (u64, u64, usize, usize) {
        unsafe {
            let bk = self.buckets.get_unchecked_mut(bidx);
            let ptr = bk.as_mut_ptr();
            let mut min_k = u64::MAX;
            let mut max_k = 0u64;
            let mut min_idx = 0usize;
            let mut live = 0usize;
            let mut i = 0usize;
            macro_rules! record {
                ($e:expr) => {{
                    let e = $e;
                    *ptr.add(live) = e;
                    if e.key < min_k {
                        min_k = e.key;
                        min_idx = live;
                    }
                    if e.key > max_k {
                        max_k = e.key;
                    }
                    live += 1;
                }};
            }
            while i + 4 <= len {
                let (e0, e1, e2, e3) = (
                    *ptr.add(i),
                    *ptr.add(i + 1),
                    *ptr.add(i + 2),
                    *ptr.add(i + 3),
                );
                let (ok0, ok1, ok2, ok3) = (
                    keep(e0.key, e0.v),
                    keep(e1.key, e1.v),
                    keep(e2.key, e2.v),
                    keep(e3.key, e3.v),
                );
                if ok0 {
                    record!(e0);
                }
                if ok1 {
                    record!(e1);
                }
                if ok2 {
                    record!(e2);
                }
                if ok3 {
                    record!(e3);
                }
                i += 4;
            }
            while i < len {
                let e = *ptr.add(i);
                if keep(e.key, e.v) {
                    record!(e);
                }
                i += 1;
            }
            bk.set_len(0);
            (min_k, max_k, min_idx, live)
        }
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    #[target_feature(enable = "avx2,avx512f,avx512vl,avx512cd,bmi1,bmi2,lzcnt")]
    unsafe fn pop_if_avx512cd(
        &mut self,
        mut keep: impl FnMut(u64, u32) -> bool,
    ) -> Option<(u64, u32)> {
        use core::arch::x86_64::*;
        while let Some(e) = self.b0.pop() {
            if keep(e.key, e.v) {
                return Some((e.key, e.v));
            }
        }
        while let Some(bidx) = self.pop_next_bucket_idx() {
            let len = unsafe { self.buckets.get_unchecked(bidx).len() };
            if len == 0 {
                continue;
            }
            if len == 1 {
                let e = unsafe {
                    self.buckets
                        .get_unchecked_mut(bidx)
                        .pop()
                        .unwrap_unchecked()
                };
                if keep(e.key, e.v) {
                    self.last = e.key;
                    return Some((e.key, e.v));
                }
                continue;
            }
            let (min_k, max_k, min_idx, live) =
                unsafe { self.compact_bucket(bidx, len, &mut keep) };
            if live == 0 {
                continue;
            }
            self.last = min_k;
            let chosen_v = unsafe { (*self.buckets.get_unchecked(bidx).as_ptr().add(min_idx)).v };
            if live > 1 {
                let rem = live - 1;
                unsafe {
                    let ptr = self.buckets.get_unchecked_mut(bidx).as_mut_ptr();
                    *ptr.add(min_idx) = *ptr.add(rem);
                    if min_k == max_k {
                        self.b0
                            .extend_from_slice(core::slice::from_raw_parts(ptr, rem));
                    } else {
                        let mut j = 0usize;
                        if rem >= 8 {
                            let min_v = _mm256_set1_epi64x(min_k as i64);
                            let c63 = _mm256_set1_epi64x(63);
                            let c15 = _mm256_set1_epi64x(15);
                            while j + 4 <= rem {
                                let e01 = _mm256_loadu_pd(ptr.add(j) as *const f64);
                                let e23 = _mm256_loadu_pd(ptr.add(j + 2) as *const f64);
                                let k0213 =
                                    _mm256_castpd_si256(_mm256_shuffle_pd::<0b0000>(e01, e23));
                                let keys = _mm256_permute4x64_epi64::<0xD8>(k0213);
                                let neq = _mm256_cmpneq_epi64_mask(keys, min_v);
                                if neq == 0 {
                                    self.b0.extend_from_slice(core::slice::from_raw_parts(
                                        ptr.add(j),
                                        4,
                                    ));
                                } else {
                                    let lz = _mm256_lzcnt_epi64(_mm256_xor_si256(keys, min_v));
                                    let bsr = _mm256_sub_epi64(c63, lz);
                                    let lvl = _mm256_and_si256(_mm256_srli_epi64::<2>(bsr), c15);
                                    let dig = _mm256_and_si256(
                                        _mm256_srlv_epi64(keys, _mm256_slli_epi64::<2>(lvl)),
                                        c15,
                                    );
                                    let nbs = _mm256_cvtepi64_epi32(_mm256_or_si256(
                                        _mm256_slli_epi64::<4>(lvl),
                                        dig,
                                    ));
                                    let nb01 = _mm_cvtsi128_si64(nbs) as u64;
                                    let nb23 = _mm_cvtsi128_si64(_mm_srli_si128::<8>(nbs)) as u64;
                                    let b_arr = [
                                        (nb01 as u32) as usize,
                                        (nb01 >> 32) as usize,
                                        (nb23 as u32) as usize,
                                        (nb23 >> 32) as usize,
                                    ];
                                    for (lane, &nb) in b_arr.iter().enumerate() {
                                        let e = *ptr.add(j + lane);
                                        if (neq & (1 << lane)) == 0 {
                                            fast_push(&mut self.b0, e);
                                        } else {
                                            *self.occ.get_unchecked_mut(nb >> 6) |=
                                                1u64 << (nb & 63);
                                            fast_push(self.buckets.get_unchecked_mut(nb), e);
                                        }
                                    }
                                }
                                j += 4;
                            }
                        }
                        while j < rem {
                            let e = *ptr.add(j);
                            if e.key == min_k {
                                fast_push(&mut self.b0, e);
                            } else {
                                let bsr = 63 - (e.key ^ min_k).leading_zeros();
                                let lvl = ((bsr >> 2) as usize) & 15;
                                let dig = ((e.key >> (lvl << 2)) & 0xF) as usize;
                                let nb = (lvl << 4) | dig;
                                *self.occ.get_unchecked_mut(nb >> 6) |= 1u64 << (nb & 63);
                                fast_push(self.buckets.get_unchecked_mut(nb), e);
                            }
                            j += 1;
                        }
                    }
                }
            }
            return Some((min_k, chosen_v));
        }
        None
    }
}

// ============================================================================
// bpath-rs v0.5.0: CSA64 Carry-Save Popcount, 512-Bit Signature SIMD & LSD Radix Sort
// ============================================================================

/// Branch-free 4-to-3 Carry-Save Adder compressing four 64-lane 1-bit masks `(m0, m1, m2, m3)`
/// into a 3-bit vertical sum `(bit0, bit1, bit2)` (`bit0 + 2*bit1 + 4*bit2 == m0 + m1 + m2 + m3`
/// across all 64 lanes simultaneously in 9 bitwise register ops).
#[inline(always)]
#[allow(dead_code)]
pub(crate) const fn csa64_compress4(m0: u64, m1: u64, m2: u64, m3: u64) -> (u64, u64, u64) {
    let x01 = m0 ^ m1;
    let c_a = (m0 & m1) | (x01 & m2);
    let s_a = x01 ^ m2;
    let bit0 = s_a ^ m3;
    let c_b = s_a & m3;
    let bit1 = c_a ^ c_b;
    let bit2 = c_a & c_b;
    (bit0, bit1, bit2)
}

/// Portable 4-way ILP unrolled popcount over a slice of 64-bit masks.
#[inline]
pub(crate) fn csa64_popcnt_words_ilp4(words: &[u64]) -> u64 {
    let mut s0 = 0u64;
    let mut s1 = 0u64;
    let mut s2 = 0u64;
    let mut s3 = 0u64;
    let (chunks, rem) = words.as_chunks::<4>();
    for c in chunks {
        s0 += u64::from(c[0].count_ones());
        s1 += u64::from(c[1].count_ones());
        s2 += u64::from(c[2].count_ones());
        s3 += u64::from(c[3].count_ones());
    }
    let mut rem_sum = 0u64;
    for &w in rem {
        rem_sum += u64::from(w.count_ones());
    }
    (s0 + s1) + (s2 + s3) + rem_sum
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx512f,avx512vpopcntdq,popcnt")]
unsafe fn csa64_popcnt_words_avx512vpopcntdq(words: &[u64]) -> u64 {
    use core::arch::x86_64::*;
    let mut acc = _mm512_setzero_si512();
    let (chunks, rem) = words.as_chunks::<8>();
    for chunk in chunks {
        let v = unsafe { _mm512_loadu_si512(chunk.as_ptr().cast::<__m512i>()) };
        acc = _mm512_add_epi64(acc, _mm512_popcnt_epi64(v));
    }
    let mut total = _mm512_reduce_add_epi64(acc) as u64;
    for &w in rem {
        total += u64::from(w.count_ones());
    }
    total
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[target_feature(enable = "popcnt")]
unsafe fn csa64_popcnt_words_x86_popcnt(words: &[u64]) -> u64 {
    csa64_popcnt_words_ilp4(words)
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
fn csa64_popcnt_words_neon(words: &[u64]) -> u64 {
    use core::arch::aarch64::{vaddlvq_u8, vcntq_u8, vld1q_u8};
    let mut total = 0u64;
    let (chunks, rem) = words.as_chunks::<4>();
    for c in chunks {
        // SAFETY: `c` has length 4 (`32` bytes), valid for two 16-byte unaligned `vld1q_u8` loads.
        unsafe {
            let ptr = c.as_ptr().cast::<u8>();
            let b0 = vcntq_u8(vld1q_u8(ptr));
            let b1 = vcntq_u8(vld1q_u8(ptr.add(16)));
            total += u64::from(vaddlvq_u8(b0)) + u64::from(vaddlvq_u8(b1));
        }
    }
    for &w in rem {
        total += u64::from(w.count_ones());
    }
    total
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn csa64_popcnt_words_wasm128(words: &[u64]) -> u64 {
    use core::arch::wasm32::*;
    let mut total = 0u64;
    let (chunks, rem) = words.as_chunks::<4>();
    for c in chunks {
        unsafe {
            let ptr = c.as_ptr().cast::<v128>();
            let p0 = i8x16_popcnt(v128_load(ptr));
            let p1 = i8x16_popcnt(v128_load(ptr.add(1)));
            let s16 = i16x8_add(
                u16x8_extadd_pairwise_u8x16(p0),
                u16x8_extadd_pairwise_u8x16(p1),
            );
            let s32 = u32x4_extadd_pairwise_u16x8(s16);
            total += u64::from(u32x4_extract_lane::<0>(s32))
                + u64::from(u32x4_extract_lane::<1>(s32))
                + u64::from(u32x4_extract_lane::<2>(s32))
                + u64::from(u32x4_extract_lane::<3>(s32));
        }
    }
    for &w in rem {
        total += u64::from(w.count_ones());
    }
    total
}

/// Hardware-accelerated `#![no_std]` multi-word popcount across `words` (`AVX-512 VPOPCNTDQ`,
/// 4-way ILP `POPCNT` on `x86_64`/`x86`, `NEON vcntq_u8` on `aarch64`, `i8x16_popcnt` on
/// `wasm32 +simd128`, and 4-way ILP SWAR fallback).
#[inline]
#[allow(dead_code)]
pub fn csa64_popcnt_words(words: &[u64]) -> u64 {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if words.len() >= 8 && crate::detect::avx512vpopcntdq() {
        // SAFETY: `avx512vpopcntdq()` verifies `AVX-512F + AVX-512VPOPCNTDQ` + OS ZMM state.
        return unsafe { csa64_popcnt_words_avx512vpopcntdq(words) };
    }
    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    if words.len() >= 4 && crate::detect::bmi2_popcnt() {
        // SAFETY: `bmi2_popcnt()` verifies hardware `POPCNT`.
        return unsafe { csa64_popcnt_words_x86_popcnt(words) };
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        return csa64_popcnt_words_neon(words);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        return csa64_popcnt_words_wasm128(words);
    }
    #[allow(unreachable_code)]
    csa64_popcnt_words_ilp4(words)
}

#[inline(always)]
pub(crate) fn sig512_hamming_words_scalar(a: &[u64; 8], b: &[u64; 8]) -> u32 {
    let c0 = (a[0] ^ b[0]).count_ones() + (a[1] ^ b[1]).count_ones();
    let c1 = (a[2] ^ b[2]).count_ones() + (a[3] ^ b[3]).count_ones();
    let c2 = (a[4] ^ b[4]).count_ones() + (a[5] ^ b[5]).count_ones();
    let c3 = (a[6] ^ b[6]).count_ones() + (a[7] ^ b[7]).count_ones();
    (c0 + c1) + (c2 + c3)
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx512f,avx512vpopcntdq")]
pub(crate) unsafe fn sig512_hamming_words_avx512(a: &[u64; 8], b: &[u64; 8]) -> u32 {
    use core::arch::x86_64::*;
    let va = unsafe { _mm512_loadu_si512(a.as_ptr().cast::<__m512i>()) };
    let vb = unsafe { _mm512_loadu_si512(b.as_ptr().cast::<__m512i>()) };
    _mm512_reduce_add_epi64(_mm512_popcnt_epi64(_mm512_xor_si512(va, vb))) as u32
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[target_feature(enable = "popcnt")]
pub(crate) unsafe fn sig512_hamming_words_popcnt(a: &[u64; 8], b: &[u64; 8]) -> u32 {
    sig512_hamming_words_scalar(a, b)
}

/// Exact 512-bit Hamming distance (`0..=512`) between two 8-word signature blocks.
#[inline]
#[allow(dead_code)]
pub(crate) fn sig512_hamming_words(a: &[u64; 8], b: &[u64; 8]) -> u32 {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if crate::detect::avx512vpopcntdq() {
        return unsafe { sig512_hamming_words_avx512(a, b) };
    }
    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    if crate::detect::bmi2_popcnt() {
        return unsafe { sig512_hamming_words_popcnt(a, b) };
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        use core::arch::aarch64::{vaddlvq_u8, vcntq_u8, veorq_u8, vld1q_u8};
        unsafe {
            let ap = a.as_ptr().cast::<u8>();
            let bp = b.as_ptr().cast::<u8>();
            let x0 = vcntq_u8(veorq_u8(vld1q_u8(ap), vld1q_u8(bp)));
            let x1 = vcntq_u8(veorq_u8(vld1q_u8(ap.add(16)), vld1q_u8(bp.add(16))));
            let x2 = vcntq_u8(veorq_u8(vld1q_u8(ap.add(32)), vld1q_u8(bp.add(32))));
            let x3 = vcntq_u8(veorq_u8(vld1q_u8(ap.add(48)), vld1q_u8(bp.add(48))));
            return (u32::from(vaddlvq_u8(x0)) + u32::from(vaddlvq_u8(x1)))
                + (u32::from(vaddlvq_u8(x2)) + u32::from(vaddlvq_u8(x3)));
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        unsafe {
            let ap = a.as_ptr().cast::<v128>();
            let bp = b.as_ptr().cast::<v128>();
            let p0 = i8x16_popcnt(v128_xor(v128_load(ap), v128_load(bp)));
            let p1 = i8x16_popcnt(v128_xor(v128_load(ap.add(1)), v128_load(bp.add(1))));
            let p2 = i8x16_popcnt(v128_xor(v128_load(ap.add(2)), v128_load(bp.add(2))));
            let p3 = i8x16_popcnt(v128_xor(v128_load(ap.add(3)), v128_load(bp.add(3))));
            let s01 = i16x8_add(
                u16x8_extadd_pairwise_u8x16(p0),
                u16x8_extadd_pairwise_u8x16(p1),
            );
            let s23 = i16x8_add(
                u16x8_extadd_pairwise_u8x16(p2),
                u16x8_extadd_pairwise_u8x16(p3),
            );
            let s32 = u32x4_extadd_pairwise_u16x8(i16x8_add(s01, s23));
            return u32x4_extract_lane::<0>(s32)
                + u32x4_extract_lane::<1>(s32)
                + u32x4_extract_lane::<2>(s32)
                + u32x4_extract_lane::<3>(s32);
        }
    }
    #[allow(unreachable_code)]
    sig512_hamming_words_scalar(a, b)
}

#[inline(always)]
pub(crate) fn sig512_missing_bits_words_scalar(doc: &[u64; 8], q: &[u64; 8]) -> u32 {
    let c0 = ((!doc[0]) & q[0]).count_ones() + ((!doc[1]) & q[1]).count_ones();
    let c1 = ((!doc[2]) & q[2]).count_ones() + ((!doc[3]) & q[3]).count_ones();
    let c2 = ((!doc[4]) & q[4]).count_ones() + ((!doc[5]) & q[5]).count_ones();
    let c3 = ((!doc[6]) & q[6]).count_ones() + ((!doc[7]) & q[7]).count_ones();
    (c0 + c1) + (c2 + c3)
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx512f,avx512vpopcntdq")]
pub(crate) unsafe fn sig512_missing_bits_words_avx512(doc: &[u64; 8], q: &[u64; 8]) -> u32 {
    use core::arch::x86_64::*;
    let vd = unsafe { _mm512_loadu_si512(doc.as_ptr().cast::<__m512i>()) };
    let vq = unsafe { _mm512_loadu_si512(q.as_ptr().cast::<__m512i>()) };
    _mm512_reduce_add_epi64(_mm512_popcnt_epi64(_mm512_andnot_si512(vd, vq))) as u32
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[target_feature(enable = "popcnt")]
pub(crate) unsafe fn sig512_missing_bits_words_popcnt(doc: &[u64; 8], q: &[u64; 8]) -> u32 {
    sig512_missing_bits_words_scalar(doc, q)
}

/// Exact count (`0..=512`) of bits set in `q` that are absent (`0`) in `doc` (`popcnt(!doc & q)`).
#[inline]
#[allow(dead_code)]
pub(crate) fn sig512_missing_bits_words(doc: &[u64; 8], q: &[u64; 8]) -> u32 {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if crate::detect::avx512vpopcntdq() {
        return unsafe { sig512_missing_bits_words_avx512(doc, q) };
    }
    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    if crate::detect::bmi2_popcnt() {
        return unsafe { sig512_missing_bits_words_popcnt(doc, q) };
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        use core::arch::aarch64::{vaddlvq_u8, vbicq_u8, vcntq_u8, vld1q_u8};
        unsafe {
            let dp = doc.as_ptr().cast::<u8>();
            let qp = q.as_ptr().cast::<u8>();
            let x0 = vcntq_u8(vbicq_u8(vld1q_u8(qp), vld1q_u8(dp)));
            let x1 = vcntq_u8(vbicq_u8(vld1q_u8(qp.add(16)), vld1q_u8(dp.add(16))));
            let x2 = vcntq_u8(vbicq_u8(vld1q_u8(qp.add(32)), vld1q_u8(dp.add(32))));
            let x3 = vcntq_u8(vbicq_u8(vld1q_u8(qp.add(48)), vld1q_u8(dp.add(48))));
            return (u32::from(vaddlvq_u8(x0)) + u32::from(vaddlvq_u8(x1)))
                + (u32::from(vaddlvq_u8(x2)) + u32::from(vaddlvq_u8(x3)));
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        unsafe {
            let dp = doc.as_ptr().cast::<v128>();
            let qp = q.as_ptr().cast::<v128>();
            let p0 = i8x16_popcnt(v128_andnot(v128_load(qp), v128_load(dp)));
            let p1 = i8x16_popcnt(v128_andnot(v128_load(qp.add(1)), v128_load(dp.add(1))));
            let p2 = i8x16_popcnt(v128_andnot(v128_load(qp.add(2)), v128_load(dp.add(2))));
            let p3 = i8x16_popcnt(v128_andnot(v128_load(qp.add(3)), v128_load(dp.add(3))));
            let s01 = i16x8_add(
                u16x8_extadd_pairwise_u8x16(p0),
                u16x8_extadd_pairwise_u8x16(p1),
            );
            let s23 = i16x8_add(
                u16x8_extadd_pairwise_u8x16(p2),
                u16x8_extadd_pairwise_u8x16(p3),
            );
            let s32 = u32x4_extadd_pairwise_u16x8(i16x8_add(s01, s23));
            return u32x4_extract_lane::<0>(s32)
                + u32x4_extract_lane::<1>(s32)
                + u32x4_extract_lane::<2>(s32)
                + u32x4_extract_lane::<3>(s32);
        }
    }
    #[allow(unreachable_code)]
    sig512_missing_bits_words_scalar(doc, q)
}

// ============================================================================
// bpath-rs v0.5.0: 64-Lane Vertical Carry-Save Adder (`Csa64HorizonSieve`)
// ============================================================================

#[inline(always)]
fn csa64_add3_to_5planes(p: &mut [u64; 5], occ: &mut u64, bit0: u64, bit1: u64, bit2: u64) {
    let k0 = p[0] & bit0;
    p[0] ^= bit0;
    let t1 = p[1] ^ bit1;
    let k1 = (p[1] & bit1) | (t1 & k0);
    p[1] = t1 ^ k0;
    let t2 = p[2] ^ bit2;
    let k2 = (p[2] & bit2) | (t2 & k1);
    p[2] = t2 ^ k1;
    let k3 = p[3] & k2;
    p[3] ^= k2;
    let k4 = p[4] & k3;
    p[4] ^= k3;
    *occ |= k4;
}

#[inline(always)]
fn csa64_add1_to_5planes(p: &mut [u64; 5], occ: &mut u64, m: u64) {
    let c0 = p[0] & m;
    p[0] ^= m;
    let c1 = p[1] & c0;
    p[1] ^= c0;
    let c2 = p[2] & c1;
    p[2] ^= c1;
    let c3 = p[3] & c2;
    p[3] ^= c2;
    let c4 = p[4] & c3;
    p[4] ^= c3;
    *occ |= c4;
}

#[inline(always)]
fn csa64_add3_to_6planes(p: &mut [u64; 6], occ: &mut u64, bit0: u64, bit1: u64, bit2: u64) {
    let k0 = p[0] & bit0;
    p[0] ^= bit0;
    let t1 = p[1] ^ bit1;
    let k1 = (p[1] & bit1) | (t1 & k0);
    p[1] = t1 ^ k0;
    let t2 = p[2] ^ bit2;
    let k2 = (p[2] & bit2) | (t2 & k1);
    p[2] = t2 ^ k1;
    let k3 = p[3] & k2;
    p[3] ^= k2;
    let k4 = p[4] & k3;
    p[4] ^= k3;
    let k5 = p[5] & k4;
    p[5] ^= k4;
    *occ |= k5;
}

#[inline(always)]
fn csa64_add1_to_6planes(p: &mut [u64; 6], occ: &mut u64, m: u64) {
    let c0 = p[0] & m;
    p[0] ^= m;
    let c1 = p[1] & c0;
    p[1] ^= c0;
    let c2 = p[2] & c1;
    p[2] ^= c1;
    let c3 = p[3] & c2;
    p[3] ^= c2;
    let c4 = p[4] & c3;
    p[4] ^= c3;
    let c5 = p[5] & c4;
    p[5] ^= c4;
    *occ |= c5;
}

#[inline]
fn csa64_popcnt_planes16_ilp4(planes: &[u64; 16]) -> u64 {
    let mut total = 0u64;
    let mut base = 0usize;
    while base < 16 {
        let c0 = u64::from(planes[base].count_ones()) << base;
        let c1 = u64::from(planes[base + 1].count_ones()) << (base + 1);
        let c2 = u64::from(planes[base + 2].count_ones()) << (base + 2);
        let c3 = u64::from(planes[base + 3].count_ones()) << (base + 3);
        total += (c0 + c1) + (c2 + c3);
        base += 4;
    }
    total
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx512f,avx512vpopcntdq")]
unsafe fn csa64_popcnt_planes16_avx512vpopcntdq(planes: &[u64; 16]) -> u64 {
    use core::arch::x86_64::*;
    let v_lo = unsafe { _mm512_loadu_si512(planes.as_ptr().cast::<__m512i>()) };
    let v_hi = unsafe { _mm512_loadu_si512(planes.as_ptr().add(8).cast::<__m512i>()) };
    let pc_lo = _mm512_popcnt_epi64(v_lo);
    let pc_hi = _mm512_popcnt_epi64(v_hi);
    let mut counts = [0u64; 16];
    unsafe {
        _mm512_storeu_si512(counts.as_mut_ptr().cast::<__m512i>(), pc_lo);
        _mm512_storeu_si512(counts.as_mut_ptr().add(8).cast::<__m512i>(), pc_hi);
    }
    let mut total = 0u64;
    let mut b = 0usize;
    while b < 16 {
        total += (counts[b] << b)
            + (counts[b + 1] << (b + 1))
            + (counts[b + 2] << (b + 2))
            + (counts[b + 3] << (b + 3));
        b += 4;
    }
    total
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[target_feature(enable = "popcnt")]
unsafe fn csa64_popcnt_planes16_x86_popcnt(planes: &[u64; 16]) -> u64 {
    csa64_popcnt_planes16_ilp4(planes)
}

#[inline]
fn csa64_popcnt_planes16(planes: &[u64; 16]) -> u64 {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if crate::detect::avx512vpopcntdq() {
        return unsafe { csa64_popcnt_planes16_avx512vpopcntdq(planes) };
    }
    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    if crate::detect::bmi2_popcnt() {
        return unsafe { csa64_popcnt_planes16_x86_popcnt(planes) };
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        use core::arch::aarch64::{
            vcntq_u8, vgetq_lane_u64, vld1q_u8, vpaddlq_u8, vpaddlq_u16, vpaddlq_u32,
        };
        let mut total = 0u64;
        let mut b = 0usize;
        while b < 16 {
            unsafe {
                let raw = vld1q_u8(planes.as_ptr().add(b).cast::<u8>());
                let cnt64 = vpaddlq_u32(vpaddlq_u16(vpaddlq_u8(vcntq_u8(raw))));
                let c_lo = vgetq_lane_u64::<0>(cnt64);
                let c_hi = vgetq_lane_u64::<1>(cnt64);
                total += (c_lo << b) + (c_hi << (b + 1));
            }
            b += 2;
        }
        return total;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        let mut total = 0u64;
        let mut b = 0usize;
        while b < 16 {
            unsafe {
                let raw = v128_load(planes.as_ptr().add(b).cast::<v128>());
                let p32 =
                    u32x4_extadd_pairwise_u16x8(u16x8_extadd_pairwise_u8x16(i8x16_popcnt(raw)));
                let c_lo = u64::from(u32x4_extract_lane::<0>(p32) + u32x4_extract_lane::<1>(p32));
                let c_hi = u64::from(u32x4_extract_lane::<2>(p32) + u32x4_extract_lane::<3>(p32));
                total += (c_lo << b) + (c_hi << (b + 1));
            }
            b += 2;
        }
        return total;
    }
    #[allow(unreachable_code)]
    csa64_popcnt_planes16_ilp4(planes)
}

/// Stack-allocated 64-lane vertical Carry-Save Adder (`~strike_occ0` horizon sieve).
///
/// Tracks up to `65,535` weighted violations across `64` candidate lanes simultaneously
/// in `16` vertical bit-planes plus a 1-bit `strike_occ` summary mask.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub struct Csa64HorizonSieve {
    pub planes: [u64; 16],
    pub strike_occ: u64,
}

impl Default for Csa64HorizonSieve {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

#[allow(dead_code)]
impl Csa64HorizonSieve {
    #[must_use]
    #[inline]
    pub const fn new() -> Self {
        Self {
            planes: [0u64; 16],
            strike_occ: 0u64,
        }
    }

    #[inline]
    pub fn reset(&mut self) {
        self.planes = [0u64; 16];
        self.strike_occ = 0u64;
    }

    /// Add `+1` violation to every candidate lane whose bit is set in `mask1`.
    #[inline]
    pub fn add_strike1(&mut self, mask1: u64) {
        let mut carry = mask1;
        let mut b = 0usize;
        self.strike_occ |= mask1;
        while carry != 0 && b < 16 {
            let cur = self.planes[b];
            self.planes[b] = cur ^ carry;
            carry &= cur;
            b += 1;
        }
    }

    /// Add four `+1` strike masks simultaneously via 4-to-3 Carry-Save compression, returning
    /// any carry out of plane 15 (`>= 65,536` overflow mask).
    #[inline]
    pub fn add_strikes4(&mut self, m0: u64, m1: u64, m2: u64, m3: u64) -> u64 {
        let any = (m0 | m1) | (m2 | m3);
        if any == 0 {
            return 0;
        }
        self.strike_occ |= any;
        let (bit0, bit1, bit2) = csa64_compress4(m0, m1, m2, m3);

        let p0 = self.planes[0];
        let c0 = p0 & bit0;
        self.planes[0] = p0 ^ bit0;

        let p1 = self.planes[1];
        let t1 = p1 ^ bit1;
        let c1 = (p1 & bit1) | (t1 & c0);
        self.planes[1] = t1 ^ c0;

        let p2 = self.planes[2];
        let t2 = p2 ^ bit2;
        let mut carry = (p2 & bit2) | (t2 & c1);
        self.planes[2] = t2 ^ c1;

        let mut b = 3usize;
        while carry != 0 && b < 16 {
            let cur = self.planes[b];
            self.planes[b] = cur ^ carry;
            carry &= cur;
            b += 1;
        }
        carry
    }

    /// Add `+2` violations to every candidate lane whose bit is set in `mask2` (starts at plane 1).
    #[inline]
    pub fn add_strike2(&mut self, mask2: u64) {
        let mut carry = mask2;
        let mut b = 1usize;
        self.strike_occ |= mask2;
        while carry != 0 && b < 16 {
            let cur = self.planes[b];
            self.planes[b] = cur ^ carry;
            carry &= cur;
            b += 1;
        }
    }

    #[inline]
    fn add_strike2_x4(&mut self, m0: u64, m1: u64, m2: u64, m3: u64) {
        let any = (m0 | m1) | (m2 | m3);
        if any == 0 {
            return;
        }
        self.strike_occ |= any;
        let (bit1, bit2, bit3) = csa64_compress4(m0, m1, m2, m3);

        let p1 = self.planes[1];
        let c1 = p1 & bit1;
        self.planes[1] = p1 ^ bit1;

        let p2 = self.planes[2];
        let t2 = p2 ^ bit2;
        let c2 = (p2 & bit2) | (t2 & c1);
        self.planes[2] = t2 ^ c1;

        let p3 = self.planes[3];
        let t3 = p3 ^ bit3;
        let mut carry = (p3 & bit3) | (t3 & c2);
        self.planes[3] = t3 ^ c2;

        let mut b = 4usize;
        while carry != 0 && b < 16 {
            let cur = self.planes[b];
            self.planes[b] = cur ^ carry;
            carry &= cur;
            b += 1;
        }
    }

    /// Batch-evaluate `strike1_masks` (and optional `+2` `strike2_masks`) across `active_lanes`,
    /// returning the 64-bit mask `(!strike_occ) & active_lanes` of **zero-violation** lanes.
    #[inline]
    pub fn sieve(
        &mut self,
        strike1_masks: &[u64],
        strike2_masks: Option<&[u64]>,
        active_lanes: u64,
    ) -> u64 {
        self.reset();
        if active_lanes == 0 {
            return 0;
        }
        match strike2_masks {
            None => {
                let (chunks, rem) = strike1_masks.as_chunks::<4>();
                for c in chunks {
                    let _ = self.add_strikes4(
                        c[0] & active_lanes,
                        c[1] & active_lanes,
                        c[2] & active_lanes,
                        c[3] & active_lanes,
                    );
                }
                for &raw1 in rem {
                    let s1 = raw1 & active_lanes;
                    if s1 != 0 {
                        self.add_strike1(s1);
                    }
                }
            }
            Some(s2_slice) => {
                let common = strike1_masks.len().min(s2_slice.len());
                let (s1_head, s1_tail) = strike1_masks.split_at(common);
                let s2_head = &s2_slice[..common];

                let (c1, r1_slice) = s1_head.as_chunks::<4>();
                let (c2, r2_slice) = s2_head.as_chunks::<4>();
                for (b1, b2) in c1.iter().zip(c2.iter()) {
                    let _ = self.add_strikes4(
                        b1[0] & active_lanes,
                        b1[1] & active_lanes,
                        b1[2] & active_lanes,
                        b1[3] & active_lanes,
                    );
                    self.add_strike2_x4(
                        b2[0] & active_lanes,
                        b2[1] & active_lanes,
                        b2[2] & active_lanes,
                        b2[3] & active_lanes,
                    );
                }
                for (&r1, &r2) in r1_slice.iter().zip(r2_slice.iter()) {
                    let m1 = r1 & active_lanes;
                    if m1 != 0 {
                        self.add_strike1(m1);
                    }
                    let m2 = r2 & active_lanes;
                    if m2 != 0 {
                        self.add_strike2(m2);
                    }
                }
                let (rem_chunks, rem_tail) = s1_tail.as_chunks::<4>();
                for c in rem_chunks {
                    let _ = self.add_strikes4(
                        c[0] & active_lanes,
                        c[1] & active_lanes,
                        c[2] & active_lanes,
                        c[3] & active_lanes,
                    );
                }
                for &raw1 in rem_tail {
                    let m1 = raw1 & active_lanes;
                    if m1 != 0 {
                        self.add_strike1(m1);
                    }
                }
            }
        }
        (!self.strike_occ) & active_lanes
    }

    /// Return the 64-bit mask of active lanes whose accumulated count is `<= threshold`
    /// in `O(16)` vertical bit-plane operations without decoding individual lanes.
    #[must_use]
    #[inline]
    pub fn survivors_within(&self, threshold: u32, active_lanes: u64) -> u64 {
        if active_lanes == 0 {
            return 0;
        }
        if threshold == 0 {
            return (!self.strike_occ) & active_lanes;
        }
        if threshold >= u32::from(u16::MAX) {
            return active_lanes;
        }
        let mut gt = 0u64;
        for (b, &plane) in self.planes.iter().enumerate() {
            if ((threshold >> b) & 1) == 0 {
                gt |= plane;
            } else {
                gt &= plane;
            }
        }
        (!gt) & active_lanes
    }

    /// Hardware-accelerated total violations summed across `active_lanes` (`AVX-512 VPOPCNTDQ`,
    /// `POPCNT`, `NEON vcntq_u8`, `WASM i8x16_popcnt`, or 4-way ILP fallback).
    #[must_use]
    #[inline]
    pub fn total_violations(&self, active_lanes: u64) -> u64 {
        if active_lanes == 0 || self.strike_occ == 0 {
            return 0;
        }
        let mut masked = [0u64; 16];
        for (dst, &p) in masked.iter_mut().zip(self.planes.iter()) {
            *dst = p & active_lanes;
        }
        csa64_popcnt_planes16(&masked)
    }

    /// `O(1)` index `0..64` of the first zero-violation lane, or `None` if all active lanes fail.
    #[must_use]
    #[inline]
    pub const fn first_zero_lane(zero_viol_mask: u64) -> Option<u32> {
        if zero_viol_mask != 0 {
            Some(zero_viol_mask.trailing_zeros())
        } else {
            None
        }
    }

    /// Decode all 64 vertical bit-sliced counters into `[u32; 64]`.
    #[must_use]
    pub fn decode_counts(&self) -> [u32; 64] {
        let mut out = [0u32; 64];
        let mut top_b = 0usize;
        let mut b = 16usize;
        while b > 0 {
            b -= 1;
            if self.planes[b] != 0 {
                top_b = b + 1;
                break;
            }
        }
        for (lane, slot) in out.iter_mut().enumerate() {
            if ((self.strike_occ >> lane) & 1) != 0 {
                let mut cnt = 0u32;
                for (plane_idx, &plane_word) in self.planes.iter().enumerate().take(top_b) {
                    cnt |= (((plane_word >> lane) & 1) as u32) << plane_idx;
                }
                *slot = cnt;
            }
        }
        out
    }
}

/// 4-way unrolled 64-lane vertical two's-complement Carry-Save Adder (`~strike_occ0`) horizon sieve.
///
/// Evaluates `strike_masks` across 64 candidate lanes simultaneously and returns the exact 64-bit
/// survivor bitmask `{ lane in 0..64 : violations[lane] <= threshold } & active_lanes`.
#[must_use]
#[allow(dead_code)]
pub fn csa64_horizon_sieve(strike_masks: &[u64], threshold: u32, active_lanes: u64) -> u64 {
    if active_lanes == 0 {
        return 0;
    }
    if usize::try_from(threshold).is_ok_and(|t| strike_masks.len() <= t) {
        return active_lanes;
    }

    if threshold == 0 {
        let (mut occ0, mut occ1, mut occ2, mut occ3) = (0u64, 0u64, 0u64, 0u64);
        let (chunks, rem) = strike_masks.as_chunks::<4>();
        for c in chunks {
            occ0 |= c[0];
            occ1 |= c[1];
            occ2 |= c[2];
            occ3 |= c[3];
        }
        let mut strike_occ = (occ0 | occ1) | (occ2 | occ3);
        for &m in rem {
            strike_occ |= m;
        }
        return (!strike_occ) & active_lanes;
    }

    if threshold <= 31 {
        let bias = 31u32 - threshold;
        let mut p = [
            if (bias & 1) != 0 { u64::MAX } else { 0 },
            if (bias & 2) != 0 { u64::MAX } else { 0 },
            if (bias & 4) != 0 { u64::MAX } else { 0 },
            if (bias & 8) != 0 { u64::MAX } else { 0 },
            if (bias & 16) != 0 { u64::MAX } else { 0 },
        ];
        let mut strike_occ0 = 0u64;
        let (chunks, rem) = strike_masks.as_chunks::<4>();
        for c in chunks {
            let (bit0, bit1, bit2) = csa64_compress4(c[0], c[1], c[2], c[3]);
            csa64_add3_to_5planes(&mut p, &mut strike_occ0, bit0, bit1, bit2);
        }
        for &m in rem {
            csa64_add1_to_5planes(&mut p, &mut strike_occ0, m);
        }
        return (!strike_occ0) & active_lanes;
    }

    if threshold <= 63 {
        let bias = 63u32 - threshold;
        let mut p = [
            if (bias & 1) != 0 { u64::MAX } else { 0 },
            if (bias & 2) != 0 { u64::MAX } else { 0 },
            if (bias & 4) != 0 { u64::MAX } else { 0 },
            if (bias & 8) != 0 { u64::MAX } else { 0 },
            if (bias & 16) != 0 { u64::MAX } else { 0 },
            0u64,
        ];
        let mut strike_occ0 = 0u64;
        let (chunks, rem) = strike_masks.as_chunks::<4>();
        for c in chunks {
            let (bit0, bit1, bit2) = csa64_compress4(c[0], c[1], c[2], c[3]);
            csa64_add3_to_6planes(&mut p, &mut strike_occ0, bit0, bit1, bit2);
        }
        for &m in rem {
            csa64_add1_to_6planes(&mut p, &mut strike_occ0, m);
        }
        return (!strike_occ0) & active_lanes;
    }

    if threshold < u32::from(u16::MAX) {
        let mut csa = Csa64HorizonSieve::new();
        let mut over16 = 0u64;
        let (chunks, rem) = strike_masks.as_chunks::<4>();
        for c in chunks {
            over16 |= csa.add_strikes4(c[0], c[1], c[2], c[3]);
        }
        for &m in rem {
            if m != 0 {
                let all_ones = csa.planes.iter().fold(u64::MAX, |acc, &w| acc & w);
                over16 |= all_ones & m;
                csa.add_strike1(m);
            }
        }
        return csa.survivors_within(threshold, active_lanes & !over16);
    }

    let mut counts = [0u32; 64];
    for block in strike_masks.chunks(65_535) {
        let mut csa = Csa64HorizonSieve::new();
        let _ = csa.sieve(block, None, active_lanes);
        let blk_counts = csa.decode_counts();
        for (acc, &val) in counts.iter_mut().zip(blk_counts.iter()) {
            *acc = acc.saturating_add(val);
        }
    }
    let mut surv = 0u64;
    for (lane, &cnt) in counts.iter().enumerate() {
        if cnt <= threshold {
            surv |= 1u64 << lane;
        }
    }
    surv & active_lanes
}

/// Multi-word batched Carry-Save Adder horizon sieve over a row-major `num_rows × words_per_row`
/// bit-matrix (`64 * words_per_row` candidate lanes), writing survivor masks to `survivors_out`
/// and returning the total surviving candidate count via SIMD/ILP popcount.
#[allow(dead_code)]
pub fn csa64_horizon_sieve_batch(
    strike_matrix: &[u64],
    words_per_row: usize,
    threshold: u32,
    active_lanes: &[u64],
    survivors_out: &mut [u64],
) -> u32 {
    if words_per_row == 0 || active_lanes.is_empty() || survivors_out.is_empty() {
        survivors_out.fill(0);
        return 0;
    }
    let w_eff = words_per_row
        .min(active_lanes.len())
        .min(survivors_out.len());
    survivors_out[w_eff..].fill(0);
    let num_rows = strike_matrix.len() / words_per_row;
    let matrix = &strike_matrix[..num_rows * words_per_row];

    if usize::try_from(threshold).is_ok_and(|t| num_rows <= t) {
        survivors_out[..w_eff].copy_from_slice(&active_lanes[..w_eff]);
        return csa64_popcnt_words(&survivors_out[..w_eff]) as u32;
    }

    if threshold == 0 {
        let mut col = 0usize;
        while col + 4 <= w_eff {
            let (mut o0, mut o1, mut o2, mut o3) = (0u64, 0u64, 0u64, 0u64);
            let mut r = 0usize;
            let stride = words_per_row;
            while r + 4 <= num_rows {
                let b0 = r * stride + col;
                let b1 = b0 + stride;
                let b2 = b1 + stride;
                let b3 = b2 + stride;
                let r0 = &matrix[b0..b0 + 4];
                let r1 = &matrix[b1..b1 + 4];
                let r2 = &matrix[b2..b2 + 4];
                let r3 = &matrix[b3..b3 + 4];
                o0 |= (r0[0] | r1[0]) | (r2[0] | r3[0]);
                o1 |= (r0[1] | r1[1]) | (r2[1] | r3[1]);
                o2 |= (r0[2] | r1[2]) | (r2[2] | r3[2]);
                o3 |= (r0[3] | r1[3]) | (r2[3] | r3[3]);
                r += 4;
            }
            while r < num_rows {
                let row = &matrix[r * stride + col..r * stride + col + 4];
                o0 |= row[0];
                o1 |= row[1];
                o2 |= row[2];
                o3 |= row[3];
                r += 1;
            }
            survivors_out[col] = (!o0) & active_lanes[col];
            survivors_out[col + 1] = (!o1) & active_lanes[col + 1];
            survivors_out[col + 2] = (!o2) & active_lanes[col + 2];
            survivors_out[col + 3] = (!o3) & active_lanes[col + 3];
            col += 4;
        }
        while col < w_eff {
            let mut occ = 0u64;
            let mut r = 0usize;
            while r + 4 <= num_rows {
                let b0 = r * words_per_row + col;
                let b1 = b0 + words_per_row;
                let b2 = b1 + words_per_row;
                let b3 = b2 + words_per_row;
                occ |= (matrix[b0] | matrix[b1]) | (matrix[b2] | matrix[b3]);
                r += 4;
            }
            while r < num_rows {
                occ |= matrix[r * words_per_row + col];
                r += 1;
            }
            survivors_out[col] = (!occ) & active_lanes[col];
            col += 1;
        }
        return csa64_popcnt_words(&survivors_out[..w_eff]) as u32;
    }

    if threshold <= 31 {
        let bias = 31u32 - threshold;
        let init5 = [
            if (bias & 1) != 0 { u64::MAX } else { 0 },
            if (bias & 2) != 0 { u64::MAX } else { 0 },
            if (bias & 4) != 0 { u64::MAX } else { 0 },
            if (bias & 8) != 0 { u64::MAX } else { 0 },
            if (bias & 16) != 0 { u64::MAX } else { 0 },
        ];

        // 2-column × 4-row register tile (12 GP registers -> zero spills on x86_64 & aarch64).
        let mut col = 0usize;
        while col + 2 <= w_eff {
            let (mut a, mut b) = (init5, init5);
            let (mut a_occ, mut b_occ) = (0u64, 0u64);
            let mut r = 0usize;
            while r + 4 <= num_rows {
                let o0 = r * words_per_row + col;
                let o1 = o0 + words_per_row;
                let o2 = o1 + words_per_row;
                let o3 = o2 + words_per_row;
                let r0 = &matrix[o0..o0 + 2];
                let r1 = &matrix[o1..o1 + 2];
                let r2 = &matrix[o2..o2 + 2];
                let r3 = &matrix[o3..o3 + 2];
                let (xa0, xa1, xa2) = csa64_compress4(r0[0], r1[0], r2[0], r3[0]);
                csa64_add3_to_5planes(&mut a, &mut a_occ, xa0, xa1, xa2);
                let (xb0, xb1, xb2) = csa64_compress4(r0[1], r1[1], r2[1], r3[1]);
                csa64_add3_to_5planes(&mut b, &mut b_occ, xb0, xb1, xb2);
                r += 4;
            }
            while r < num_rows {
                let row = &matrix[r * words_per_row + col..r * words_per_row + col + 2];
                csa64_add1_to_5planes(&mut a, &mut a_occ, row[0]);
                csa64_add1_to_5planes(&mut b, &mut b_occ, row[1]);
                r += 1;
            }
            survivors_out[col] = (!a_occ) & active_lanes[col];
            survivors_out[col + 1] = (!b_occ) & active_lanes[col + 1];
            col += 2;
        }
        if col < w_eff {
            let mut a = init5;
            let mut a_occ = 0u64;
            let mut r = 0usize;
            while r + 4 <= num_rows {
                let o0 = r * words_per_row + col;
                let o1 = o0 + words_per_row;
                let o2 = o1 + words_per_row;
                let o3 = o2 + words_per_row;
                let (xa0, xa1, xa2) =
                    csa64_compress4(matrix[o0], matrix[o1], matrix[o2], matrix[o3]);
                csa64_add3_to_5planes(&mut a, &mut a_occ, xa0, xa1, xa2);
                r += 4;
            }
            while r < num_rows {
                csa64_add1_to_5planes(&mut a, &mut a_occ, matrix[r * words_per_row + col]);
                r += 1;
            }
            survivors_out[col] = (!a_occ) & active_lanes[col];
        }
        return csa64_popcnt_words(&survivors_out[..w_eff]) as u32;
    }

    if threshold <= 63 {
        let bias = 63u32 - threshold;
        let init6 = [
            if (bias & 1) != 0 { u64::MAX } else { 0 },
            if (bias & 2) != 0 { u64::MAX } else { 0 },
            if (bias & 4) != 0 { u64::MAX } else { 0 },
            if (bias & 8) != 0 { u64::MAX } else { 0 },
            if (bias & 16) != 0 { u64::MAX } else { 0 },
            0u64,
        ];
        for col in 0..w_eff {
            let mut p = init6;
            let mut occ = 0u64;
            let mut r = 0usize;
            while r + 4 <= num_rows {
                let o0 = r * words_per_row + col;
                let o1 = o0 + words_per_row;
                let o2 = o1 + words_per_row;
                let o3 = o2 + words_per_row;
                let (bit0, bit1, bit2) =
                    csa64_compress4(matrix[o0], matrix[o1], matrix[o2], matrix[o3]);
                csa64_add3_to_6planes(&mut p, &mut occ, bit0, bit1, bit2);
                r += 4;
            }
            while r < num_rows {
                csa64_add1_to_6planes(&mut p, &mut occ, matrix[r * words_per_row + col]);
                r += 1;
            }
            survivors_out[col] = (!occ) & active_lanes[col];
        }
        return csa64_popcnt_words(&survivors_out[..w_eff]) as u32;
    }

    let mut col_buf = Vec::with_capacity(num_rows);
    for col in 0..w_eff {
        col_buf.clear();
        for r in 0..num_rows {
            col_buf.push(matrix[r * words_per_row + col]);
        }
        survivors_out[col] = csa64_horizon_sieve(&col_buf, threshold, active_lanes[col]);
    }
    csa64_popcnt_words(&survivors_out[..w_eff]) as u32
}

/// Portable SWAR 64-byte nonzero-byte mask + Gray code fold (`bit i == 1` iff byte `i` of
/// `words` in little-endian lane order is nonzero, followed by `key ^ (key >> 1)`).
#[inline(always)]
pub(crate) fn fold_sig_gray64_words_swar(words: &[u64; 8]) -> u64 {
    let mut key = 0u64;
    for (lane, &w) in words.iter().enumerate() {
        let hi = ((w & 0x7F7F_7F7F_7F7F_7F7F).wrapping_add(0x7F7F_7F7F_7F7F_7F7F)) | w;
        let bits8 = (((hi >> 7) & 0x0101_0101_0101_0101).wrapping_mul(0x0102_0408_1020_4080)) >> 56;
        key |= bits8 << (lane * 8);
    }
    key ^ (key >> 1)
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "sse2",
    target_endian = "little"
))]
#[target_feature(enable = "avx512f,avx512bw")]
pub(crate) unsafe fn fold_sig_gray64_words_avx512bw(words: &[u64; 8]) -> u64 {
    use core::arch::x86_64::*;
    let v = unsafe { _mm512_loadu_si512(words.as_ptr().cast::<__m512i>()) };
    let key = _mm512_test_epi8_mask(v, v);
    key ^ (key >> 1)
}

#[cfg(all(
    any(target_arch = "x86_64", target_arch = "x86"),
    target_feature = "sse2",
    target_endian = "little"
))]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn fold_sig_gray64_words_avx2(words: &[u64; 8]) -> u64 {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;
    let zero = _mm256_setzero_si256();
    let ptr = words.as_ptr().cast::<__m256i>();
    let lo_eq = _mm256_cmpeq_epi8(unsafe { _mm256_loadu_si256(ptr) }, zero);
    let hi_eq = _mm256_cmpeq_epi8(unsafe { _mm256_loadu_si256(ptr.add(1)) }, zero);
    let lo = (!(_mm256_movemask_epi8(lo_eq) as u32)) as u64;
    let hi = (!(_mm256_movemask_epi8(hi_eq) as u32)) as u64;
    let key = lo | (hi << 32);
    key ^ (key >> 1)
}

/// Fold an 8-word (64-byte) signature into a locality-preserving 64-bit Gray-coded key
/// (`1` instruction `_mm512_test_epi8_mask` on `AVX-512BW`, `6` instructions on `AVX2`,
/// `i8x16_bitmask` on `WASM simd128`, and portable SWAR fallback).
#[inline]
#[allow(dead_code)]
pub(crate) fn fold_sig_gray64_words(words: &[u64; 8]) -> u64 {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "sse2",
        target_endian = "little"
    ))]
    if crate::detect::avx512bw() {
        return unsafe { fold_sig_gray64_words_avx512bw(words) };
    }
    #[cfg(all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2",
        target_endian = "little"
    ))]
    if crate::detect::avx2() {
        return unsafe { fold_sig_gray64_words_avx2(words) };
    }
    #[cfg(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        target_endian = "little"
    ))]
    {
        use core::arch::wasm32::*;
        unsafe {
            let zero = i8x16_splat(0);
            let p = words.as_ptr().cast::<v128>();
            let m0 = u64::from(i8x16_bitmask(i8x16_ne(v128_load(p), zero)) as u16);
            let m1 = u64::from(i8x16_bitmask(i8x16_ne(v128_load(p.add(1)), zero)) as u16);
            let m2 = u64::from(i8x16_bitmask(i8x16_ne(v128_load(p.add(2)), zero)) as u16);
            let m3 = u64::from(i8x16_bitmask(i8x16_ne(v128_load(p.add(3)), zero)) as u16);
            let key = m0 | (m1 << 16) | (m2 << 32) | (m3 << 48);
            return key ^ (key >> 1);
        }
    }
    #[allow(unreachable_code)]
    fold_sig_gray64_words_swar(words)
}

/// Stable $O(n)$ 8-bit LSD radix sort over `(key_u64, payload_u32)` pairs with single-pass
/// 8-byte histogram precomputation and automatic zero-cost skip of constant byte lanes.
#[allow(dead_code)]
pub(crate) fn radix_sort_u64_u32(pairs: &mut [(u64, u32)], scratch: &mut Vec<(u64, u32)>) {
    let n = pairs.len();
    if n < 64 {
        pairs.sort_by_key(|p| p.0);
        return;
    }
    let mut hists = [[0u32; 256]; 8];
    for &(k, _) in pairs.iter() {
        hists[0][(k & 0xFF) as usize] += 1;
        hists[1][((k >> 8) & 0xFF) as usize] += 1;
        hists[2][((k >> 16) & 0xFF) as usize] += 1;
        hists[3][((k >> 24) & 0xFF) as usize] += 1;
        hists[4][((k >> 32) & 0xFF) as usize] += 1;
        hists[5][((k >> 40) & 0xFF) as usize] += 1;
        hists[6][((k >> 48) & 0xFF) as usize] += 1;
        hists[7][(k >> 56) as usize] += 1;
    }

    let n_u32 = n as u32;
    let mut active_passes = [0usize; 8];
    let mut num_active = 0usize;
    for (byte_idx, hist) in hists.iter_mut().enumerate() {
        if !hist.contains(&n_u32) {
            let mut sum = 0u32;
            for c in hist.iter_mut() {
                let cnt = *c;
                *c = sum;
                sum += cnt;
            }
            active_passes[num_active] = byte_idx;
            num_active += 1;
        }
    }
    if num_active == 0 {
        return;
    }

    if scratch.len() < n {
        scratch.resize(n, (0, 0));
    }
    let buf_b = &mut scratch[..n];
    let mut in_a = true;
    for &byte_idx in &active_passes[..num_active] {
        let shift = byte_idx * 8;
        let offs = &mut hists[byte_idx];
        if in_a {
            let dst = buf_b.as_mut_ptr();
            for &item in pairs.iter() {
                let b = ((item.0 >> shift) & 0xFF) as usize;
                unsafe {
                    let pos = *offs.get_unchecked(b) as usize;
                    *offs.get_unchecked_mut(b) = (pos + 1) as u32;
                    *dst.add(pos) = item;
                }
            }
        } else {
            let dst = pairs.as_mut_ptr();
            for &item in buf_b.iter() {
                let b = ((item.0 >> shift) & 0xFF) as usize;
                unsafe {
                    let pos = *offs.get_unchecked(b) as usize;
                    *offs.get_unchecked_mut(b) = (pos + 1) as u32;
                    *dst.add(pos) = item;
                }
            }
        }
        in_a = !in_a;
    }
    if !in_a {
        pairs.copy_from_slice(buf_b);
    }
}

/// Exact $O(m)$ Monge shortest-path DAG coalescer for sorted byte extents `(start, end)`.
///
/// Minimizes $\sum_u (\alpha + (\text{end}_u - \text{start}_u))$ subject to
/// $\text{end}_u - \text{start}_u \le \text{max\_unit}$ (single extents longer than `max_unit`
/// remain solo units). Returns inclusive-exclusive group index ranges `(first, last)` over
/// `extents`.
///
/// Notice the structural simplification: merging consecutive extents $i..j$ pays
/// $\alpha + (b_{j-1} - a_i)$ vs splitting at $k$ which pays
/// $\alpha + (b_{k-1} - a_i) + \alpha + (b_{j-1} - a_k)$, so the exact delta is
/// $\text{gap}_k - \alpha$ where $\text{gap}_k = a_k - b_{k-1}$. Therefore a split at $k$
/// strictly improves total cost whenever $\text{gap}_k > \alpha$, and within any contiguous
/// run of gaps $\le \alpha$ a monotonic-deque DP enforces the `max_unit` cap optimally in $O(m)$.
#[allow(dead_code)]
pub(crate) fn coalesce_extents_dag(
    extents: &[(u64, u64)],
    alpha_gap: u64,
    max_unit: u64,
) -> Vec<(usize, usize)> {
    let m = extents.len();
    if m == 0 {
        return Vec::new();
    }
    let mut groups = Vec::new();
    let mut run_start = 0usize;
    while run_start < m {
        let mut run_end = run_start + 1;
        let mut cur_max_end = extents[run_start].1;
        while run_end < m {
            let (s, e) = extents[run_end];
            if s < extents[run_end - 1].0 || s.saturating_sub(cur_max_end) > alpha_gap {
                break;
            }
            cur_max_end = cur_max_end.max(e);
            run_end += 1;
        }
        let len = run_end - run_start;
        if len == 1 || extents[run_end - 1].1.saturating_sub(extents[run_start].0) <= max_unit {
            groups.push((run_start, run_end));
            run_start = run_end;
            continue;
        }
        // Exact O(len) monotonic-deque shortest-path DP inside the run:
        // dp[j] = min_{i < j, span(i..j) <= max_unit or i == j-1} (dp[i] - a_i) + alpha + max_end(i..j)
        // Prefix max_end is monotonic on sorted extents, so f(i) = dp[i] - a_i is independent of j.
        let mut dp = vec![0u128; len + 1];
        let mut prev = vec![0usize; len + 1];
        let mut pref_end = vec![0u64; len + 1];
        for t in 0..len {
            pref_end[t + 1] = pref_end[t].max(extents[run_start + t].1);
        }
        let mut dq: VecDeque<(usize, i128)> = VecDeque::with_capacity(len.min(64));
        dq.push_back((0, -(extents[run_start].0 as i128)));
        for j in 1..=len {
            let end_j = pref_end[j];
            while let Some(&(i, _)) = dq.front() {
                if i + 1 < j && end_j.saturating_sub(extents[run_start + i].0) > max_unit {
                    dq.pop_front();
                } else {
                    break;
                }
            }
            let (best_i, best_val) = dq.front().copied().unwrap_or((
                j - 1,
                dp[j - 1] as i128 - extents[run_start + j - 1].0 as i128,
            ));
            let cost = (best_val + (end_j as i128) + (alpha_gap as i128)).max(0) as u128;
            dp[j] = cost;
            prev[j] = best_i;
            if j < len {
                let key_j = dp[j] as i128 - extents[run_start + j].0 as i128;
                while let Some(&(_, back_val)) = dq.back() {
                    if back_val >= key_j {
                        dq.pop_back();
                    } else {
                        break;
                    }
                }
                dq.push_back((j, key_j));
            }
        }
        let base_len = groups.len();
        let mut cur = len;
        while cur > 0 {
            let p = prev[cur];
            groups.push((run_start + p, run_start + cur));
            cur = p;
        }
        groups[base_len..].reverse();
        run_start = run_end;
    }
    groups
}

// ============================================================================
// 11. Sublinear `bpath-qft` Frontier Containers: `Occ3Tree` & `EpochSparseMap`
// ============================================================================

/// Number of addressable slots in a single [`Occ3Tree`] (`64^3 = 262,144`).
pub const OCC3_SLOTS: usize = 262_144;
const OCC3_W0: usize = 4_096;
const OCC3_W1: usize = 64;

/// 3-level 64-ary bit-occupancy and dual-hole priority tree (`262,144` slots in `33.3 KiB` L1
/// cache, ported from `bpath-qft` `BPOcc3Tree`).
///
/// Supports $O(1)$ branch-minimal `set`, `clear`, `test`, `min`, `max`, `pop_min`, `next_from`,
/// `next_hole_from`, and sparse zero-`memset` [`Occ3Tree::clear_all_fast`] (touching only the
/// occupied `occ1` / `occ0` words instead of zeroing `32 KiB`).
#[derive(Clone, Debug)]
pub struct Occ3Tree {
    occ2: u64,
    occ1: [u64; OCC3_W1],
    occ0: alloc::boxed::Box<[u64; OCC3_W0]>,
    hole2: u64,
    hole1: [u64; OCC3_W1],
}

impl Default for Occ3Tree {
    fn default() -> Self {
        Self::new()
    }
}

impl Occ3Tree {
    /// Allocate a fresh empty [`Occ3Tree`] (`occ == 0`, all holes available).
    #[must_use]
    pub fn new() -> Self {
        Self {
            occ2: 0,
            occ1: [0u64; OCC3_W1],
            occ0: alloc::boxed::Box::new([0u64; OCC3_W0]),
            hole2: u64::MAX,
            hole1: [u64::MAX; OCC3_W1],
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.occ2 == 0
    }

    /// Insert `slot` (`< 262,144`, clamped if larger) in $O(1)$ register ops.
    #[inline]
    pub fn set(&mut self, slot: u32) {
        let s = (slot as usize).min(OCC3_SLOTS - 1);
        let w0 = s >> 6;
        let w1 = s >> 12;
        let m0 = 1u64 << (s & 63);
        let m1 = 1u64 << (w0 & 63);
        let m2 = 1u64 << w1;

        let nw0 = self.occ0[w0] | m0;
        self.occ0[w0] = nw0;
        self.occ1[w1] |= m1;
        self.occ2 |= m2;

        if nw0 == u64::MAX {
            let nh1 = self.hole1[w1] & !m1;
            self.hole1[w1] = nh1;
            if nh1 == 0 {
                self.hole2 &= !m2;
            }
        }
    }

    /// Remove `slot` (`< 262,144`, clamped if larger) in $O(1)$ register ops.
    #[inline]
    pub fn clear(&mut self, slot: u32) {
        let s = (slot as usize).min(OCC3_SLOTS - 1);
        let w0 = s >> 6;
        let w1 = s >> 12;
        let m0 = 1u64 << (s & 63);
        let m1 = 1u64 << (w0 & 63);
        let m2 = 1u64 << w1;

        let nw0 = self.occ0[w0] & !m0;
        self.occ0[w0] = nw0;
        self.hole1[w1] |= m1;
        self.hole2 |= m2;

        if nw0 == 0 {
            let no1 = self.occ1[w1] & !m1;
            self.occ1[w1] = no1;
            if no1 == 0 {
                self.occ2 &= !m2;
            }
        }
    }

    /// Test whether `slot` (`< 262,144`) is currently set.
    #[inline]
    #[must_use]
    pub fn test(&self, slot: u32) -> bool {
        let s = slot as usize;
        s < OCC3_SLOTS && ((self.occ0[s >> 6] >> (s & 63)) & 1) != 0
    }

    /// Minimum set slot in $O(1)$ (3 `tzcnt` ops), or `None` if empty.
    #[inline]
    #[must_use]
    pub fn min(&self) -> Option<u32> {
        if self.occ2 == 0 {
            return None;
        }
        let w1 = self.occ2.trailing_zeros() as usize;
        let b1 = self.occ1[w1].trailing_zeros() as usize;
        let w0 = (w1 << 6) | b1;
        Some(((w0 << 6) as u32) | self.occ0[w0].trailing_zeros())
    }

    /// Maximum set slot in $O(1)$ (3 `lzcnt` ops), or `None` if empty.
    #[inline]
    #[must_use]
    pub fn max(&self) -> Option<u32> {
        if self.occ2 == 0 {
            return None;
        }
        let w1 = 63 - (self.occ2.leading_zeros() as usize);
        let b1 = 63 - (self.occ1[w1].leading_zeros() as usize);
        let w0 = (w1 << 6) | b1;
        let b0 = 63 - self.occ0[w0].leading_zeros();
        Some(((w0 << 6) as u32) | b0)
    }

    /// Atomically extract and clear the minimum set slot in $O(1)$.
    #[inline]
    pub fn pop_min(&mut self) -> Option<u32> {
        let m = self.min()?;
        self.clear(m);
        Some(m)
    }

    /// Smallest set slot `>= start_slot` in $O(1)$, or `None` if none exists.
    #[inline]
    #[must_use]
    pub fn next_from(&self, start_slot: u32) -> Option<u32> {
        let s = start_slot as usize;
        if s >= OCC3_SLOTS || self.occ2 == 0 {
            return None;
        }
        let w0 = s >> 6;
        let m0 = self.occ0[w0] & (u64::MAX << (s & 63));
        if m0 != 0 {
            return Some(((w0 << 6) as u32) | m0.trailing_zeros());
        }
        let w1 = w0 >> 6;
        let next_b1 = (w0 & 63) + 1;
        if next_b1 < 64 {
            let m1 = self.occ1[w1] & (u64::MAX << next_b1);
            if m1 != 0 {
                let nw0 = (w1 << 6) | (m1.trailing_zeros() as usize);
                return Some(((nw0 << 6) as u32) | self.occ0[nw0].trailing_zeros());
            }
        }
        if w1 + 1 < 64 {
            let m2 = self.occ2 & (u64::MAX << (w1 + 1));
            if m2 != 0 {
                let nw1 = m2.trailing_zeros() as usize;
                let nw0 = (nw1 << 6) | (self.occ1[nw1].trailing_zeros() as usize);
                return Some(((nw0 << 6) as u32) | self.occ0[nw0].trailing_zeros());
            }
        }
        None
    }

    /// Smallest **unset** slot (hole) `>= start_slot` in $O(1)$, or `None` if `[start_slot..262144)` is full.
    #[inline]
    #[must_use]
    pub fn next_hole_from(&self, start_slot: u32) -> Option<u32> {
        let s = start_slot as usize;
        if s >= OCC3_SLOTS || self.hole2 == 0 {
            return None;
        }
        let w0 = s >> 6;
        let h0 = (!self.occ0[w0]) & (u64::MAX << (s & 63));
        if h0 != 0 {
            return Some(((w0 << 6) as u32) | h0.trailing_zeros());
        }
        let w1 = w0 >> 6;
        let next_b1 = (w0 & 63) + 1;
        if next_b1 < 64 {
            let h1 = self.hole1[w1] & (u64::MAX << next_b1);
            if h1 != 0 {
                let nw0 = (w1 << 6) | (h1.trailing_zeros() as usize);
                return Some(((nw0 << 6) as u32) | (!self.occ0[nw0]).trailing_zeros());
            }
        }
        if w1 + 1 < 64 {
            let h2 = self.hole2 & (u64::MAX << (w1 + 1));
            if h2 != 0 {
                let nw1 = h2.trailing_zeros() as usize;
                let nw0 = (nw1 << 6) | (self.hole1[nw1].trailing_zeros() as usize);
                return Some(((nw0 << 6) as u32) | (!self.occ0[nw0]).trailing_zeros());
            }
        }
        None
    }

    /// Sparse zero-`memset` reset: walks only active bits in `occ2` and `occ1`, resetting the tree
    /// in $O(|\text{active words}|)$ instead of clearing all `32 KiB` of `occ0`.
    #[inline]
    pub fn clear_all_fast(&mut self) {
        let mut m2 = self.occ2;
        self.occ2 = 0;
        self.hole2 = u64::MAX;
        while m2 != 0 {
            let w1 = m2.trailing_zeros() as usize;
            m2 &= m2 - 1;
            let mut m1 = self.occ1[w1];
            self.occ1[w1] = 0;
            self.hole1[w1] = u64::MAX;
            while m1 != 0 {
                let b1 = m1.trailing_zeros() as usize;
                m1 &= m1 - 1;
                self.occ0[(w1 << 6) | b1] = 0;
            }
        }
    }
}

/// Power-of-two open-addressed `u64 -> u64` hash table with 32-bit epoch generation stamps
/// (`O(1)` virtual clear with zero `memset`, ported from `bpath-qft` `BPEpochSparseMap`).
#[derive(Clone, Debug)]
pub struct EpochSparseMap {
    mask: usize,
    epoch: u32,
    stamp: Vec<u32>,
    keys: Vec<u64>,
    vals: Vec<u64>,
}

impl EpochSparseMap {
    /// Create a map with capacity rounded up to a power of two (`>= 8`).
    #[must_use]
    pub fn with_capacity(min_cap: usize) -> Self {
        let cap = min_cap.max(8).next_power_of_two();
        Self {
            mask: cap - 1,
            epoch: 1,
            stamp: vec![0u32; cap],
            keys: vec![0u64; cap],
            vals: vec![0u64; cap],
        }
    }

    #[inline]
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.mask + 1
    }

    /// Advance the active epoch, logically clearing all entries in $O(1)$ (zero `memset` except on
    /// `u32::MAX` wraparound once every $4.29 \times 10^9$ epochs).
    #[inline]
    pub fn next_epoch(&mut self) -> u32 {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.stamp.fill(0);
            self.epoch = 1;
        }
        self.epoch
    }

    #[inline(always)]
    fn hash_key(mut k: u64) -> usize {
        k ^= k >> 30;
        k = k.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        k ^= k >> 27;
        k = k.wrapping_mul(0x94D0_49BB_1331_11EB);
        (k ^ (k >> 31)) as usize
    }

    /// Look up `key` in the current epoch.
    #[inline]
    #[must_use]
    pub fn get(&self, key: u64) -> Option<u64> {
        let mut slot = Self::hash_key(key) & self.mask;
        for _ in 0..=self.mask {
            let st = self.stamp[slot];
            if st != self.epoch {
                return None;
            }
            if self.keys[slot] == key {
                return Some(self.vals[slot]);
            }
            slot = (slot + 1) & self.mask;
        }
        None
    }

    /// Insert or overwrite `(key, val)` in the current epoch.
    #[inline]
    pub fn put(&mut self, key: u64, val: u64) {
        let mut slot = Self::hash_key(key) & self.mask;
        for _ in 0..=self.mask {
            if self.stamp[slot] != self.epoch {
                self.stamp[slot] = self.epoch;
                self.keys[slot] = key;
                self.vals[slot] = val;
                return;
            }
            if self.keys[slot] == key {
                self.vals[slot] = val;
                return;
            }
            slot = (slot + 1) & self.mask;
        }
        self.grow();
        self.put(key, val);
    }

    /// Insert `(cost, payload)` packed as `((cost as u64) << 32) | (payload as u64)` iff `key` is
    /// absent or `cost` strictly improves the existing upper-32-bit cost; returns `true` if updated.
    #[inline]
    pub fn put_min_u32(&mut self, key: u64, cost: u32, payload: u32) -> bool {
        let packed = (u64::from(cost) << 32) | u64::from(payload);
        let mut slot = Self::hash_key(key) & self.mask;
        for _ in 0..=self.mask {
            if self.stamp[slot] != self.epoch {
                self.stamp[slot] = self.epoch;
                self.keys[slot] = key;
                self.vals[slot] = packed;
                return true;
            }
            if self.keys[slot] == key {
                let prev_cost = (self.vals[slot] >> 32) as u32;
                if cost < prev_cost {
                    self.vals[slot] = packed;
                    return true;
                }
                return false;
            }
            slot = (slot + 1) & self.mask;
        }
        self.grow();
        self.put_min_u32(key, cost, payload)
    }

    fn grow(&mut self) {
        let new_cap = (self.mask + 1) * 2;
        let new_mask = new_cap - 1;
        let mut n_stamp = vec![0u32; new_cap];
        let mut n_keys = vec![0u64; new_cap];
        let mut n_vals = vec![0u64; new_cap];
        for i in 0..=self.mask {
            if self.stamp[i] == self.epoch {
                let k = self.keys[i];
                let mut s = Self::hash_key(k) & new_mask;
                while n_stamp[s] == self.epoch {
                    s = (s + 1) & new_mask;
                }
                n_stamp[s] = self.epoch;
                n_keys[s] = k;
                n_vals[s] = self.vals[i];
            }
        }
        self.mask = new_mask;
        self.stamp = n_stamp;
        self.keys = n_keys;
        self.vals = n_vals;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gen_stamp_and_f64_ord_and_heap4_exact() {
        let mut gs = GenStamp::default();
        let e1 = gs.next_epoch(16);
        assert!(!gs.mark_and_check(3, e1));
        assert!(gs.mark_and_check(3, e1));
        let e2 = gs.next_epoch(16);
        assert!(!gs.mark_and_check(3, e2));

        let vals = [
            f64::NEG_INFINITY,
            -1e100,
            -1.5,
            -0.0,
            0.0,
            1e-300,
            1.5,
            1e100,
            f64::INFINITY,
        ];
        for w in vals.windows(2) {
            let a = f64_to_ord64(w[0]);
            let b = f64_to_ord64(w[1]);
            if w[0] == 0.0 && w[1] == 0.0 {
                assert_eq!(a, b);
            } else {
                assert!(a < b);
            }
            assert_eq!(ord64_to_f64(a), if w[0] == 0.0 { 0.0 } else { w[0] });
        }

        let mut h = Heap4::with_capacity(4);
        for (i, &x) in [10u64, 50, 20, 90, 30, 70, 5, 100, 60].iter().enumerate() {
            h.push_top_k(3, x, i as u32);
        }
        let mut out = Vec::new();
        while let Some((k, _)) = h.pop() {
            out.push(k);
        }
        assert_eq!(out, vec![70, 90, 100]);
    }

    #[test]
    fn swar_bucket_arena_and_coalesce_dag_exact() {
        let mut arena = SwarBucketArena::with_buckets(4, 8);
        arena.push_fifo(2, 10);
        arena.push_fifo(0, 20);
        arena.push_fifo(2, 30);
        arena.push_fifo(2, 40);
        assert_eq!(arena.iter_bucket(2).collect::<Vec<_>>(), vec![10, 30, 40]);
        assert_eq!(arena.iter_bucket(0).collect::<Vec<_>>(), vec![20]);
        assert!(arena.is_bucket_empty(1));

        let ext = [(0, 100), (30_000, 30_100), (60_000, 60_100)];
        assert_eq!(
            coalesce_extents_dag(&ext, 0, 1 << 20),
            vec![(0, 1), (1, 2), (2, 3)]
        );
        assert_eq!(coalesce_extents_dag(&ext, 64_000, 1 << 20), vec![(0, 3)]);
        let ext2 = [(0, 40), (50, 90), (100, 140), (150, 190)];
        let g = coalesce_extents_dag(&ext2, 30, 100);
        assert_eq!(g, vec![(0, 2), (2, 4)]);
    }

    #[test]
    fn fast_push_extend_smallbuf_and_f32_ord_exact() {
        let mut v = Vec::new();
        for i in 0..100u32 {
            fast_push(&mut v, i);
        }
        assert_eq!(v.len(), 100);
        assert_eq!(v[99], 99);

        let mut b = Vec::new();
        fast_extend_bytes(&mut b, b"hello ");
        fast_extend_bytes(&mut b, b"world");
        assert_eq!(b.as_slice(), b"hello world");

        let mut sb = SmallBuf::<alloc::string::String, 4>::new();
        for i in 0..4 {
            sb.push(alloc::format!("k{i}"));
        }
        assert!(matches!(sb, SmallBuf::Stack { .. }));
        assert_eq!(sb.pop().as_deref(), Some("k3"));
        sb.push(alloc::string::String::from("k3b"));
        sb.push(alloc::string::String::from("k4"));
        assert!(matches!(sb, SmallBuf::Heap(_)));
        assert_eq!(sb.len(), 5);
        assert_eq!(sb[4], "k4");
        let vec_out = sb.into_vec();
        assert_eq!(vec_out, vec!["k0", "k1", "k2", "k3b", "k4"]);

        let mut sb2 = SmallBuf::<alloc::string::String, 4>::new();
        sb2.push(alloc::string::String::from("a"));
        sb2.push(alloc::string::String::from("b"));
        sb2.clear();
        assert!(sb2.is_empty());

        let fvals = [-100.0f32, -1.5, -0.0, 0.0, 1.5, 100.0];
        for w in fvals.windows(2) {
            let a = f32_to_ord32(w[0]);
            let b = f32_to_ord32(w[1]);
            if w[0] == 0.0 && w[1] == 0.0 {
                assert_eq!(a, b);
            } else {
                assert!(a < b);
            }
            assert_eq!(ord32_to_f32(a), if w[0] == 0.0 { 0.0 } else { w[0] });
        }
        assert_eq!(pos_f64_to_ord64(-0.0), pos_f64_to_ord64(0.0));
        assert_eq!(ord64_to_pos_f64(pos_f64_to_ord64(42.5)), 42.5);
    }

    #[test]
    fn csa64_sig512_gray64_radix_sort_and_radix16_exact() {
        let (b0, b1, b2) = csa64_compress4(0xF0F0, 0xFF00, 0xAAAA, 0x5555);
        for bit in 0..16 {
            let sum = ((0xF0F0 >> bit) & 1)
                + ((0xFF00 >> bit) & 1)
                + ((0xAAAA >> bit) & 1)
                + ((0x5555 >> bit) & 1);
            let got = ((b0 >> bit) & 1) + 2 * ((b1 >> bit) & 1) + 4 * ((b2 >> bit) & 1);
            assert_eq!(got, sum);
        }

        let words: Vec<u64> = (0..37u64)
            .map(|i| i.wrapping_mul(0x9E37_79B9_7F4A_7C15))
            .collect();
        let want_pc: u64 = words.iter().map(|w| u64::from(w.count_ones())).sum();
        assert_eq!(csa64_popcnt_words(&words), want_pc);
        assert_eq!(csa64_popcnt_words_ilp4(&words), want_pc);

        let mut sa = [0u64; 8];
        let mut sb = [0u64; 8];
        for i in 0..8 {
            sa[i] = (i as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93) ^ 0x0100_8000_0040_0000;
            sb[i] = (i as u64 + 7).wrapping_mul(0xA076_1D64_78BD_642F);
        }
        assert_eq!(
            sig512_hamming_words(&sa, &sb),
            sig512_hamming_words_scalar(&sa, &sb)
        );
        assert_eq!(fold_sig_gray64_words(&sa), fold_sig_gray64_words_swar(&sa));
        assert_eq!(fold_sig_gray64_words(&sb), fold_sig_gray64_words_swar(&sb));

        let mut pairs: Vec<(u64, u32)> = (0..500u32)
            .map(|i| ((u64::from(i).wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 12, i))
            .collect();
        let mut expected = pairs.clone();
        expected.sort_by_key(|p| p.0);
        let mut scratch = Vec::new();
        radix_sort_u64_u32(&mut pairs, &mut scratch);
        assert_eq!(pairs, expected);

        let mut rq = Radix16::default();
        rq.clear(10);
        let mut settled = [false; 64];
        for (i, &k) in [
            50u64, 10, 900, 12, 10, 42, 12, 777, 1024, 33, 44, 55, 66, 77, 88, 99,
        ]
        .iter()
        .enumerate()
        {
            rq.push(k, (i % 12) as u32);
        }
        let mut prev_k = 10u64;
        let mut popped = 0usize;
        while let Some((k, v)) = rq.pop_unsettled(|u| !settled[u as usize]) {
            settled[v as usize] = true;
            assert!(k >= prev_k);
            prev_k = k;
            popped += 1;
        }
        assert_eq!(popped, 12);

        let mut h = Heap4::with_capacity(3);
        let mut has_fl = false;
        let mut fl = 0u64;
        for &x in &[0u64, 0, 5, 2, 9, 1, 7] {
            h.push_top_k_with_floor(3, &mut has_fl, &mut fl, x, ());
        }
        let mut top = Vec::new();
        while let Some((k, ())) = h.pop() {
            top.push(k);
        }
        assert_eq!(top, vec![5, 7, 9]);
    }

    #[test]
    fn csa64_horizon_sieve_and_missing_bits_match_scalar_reference() {
        fn splitmix64(state: &mut u64) -> u64 {
            *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = *state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn scalar_sieve_ref(masks: &[u64], thresh: u32, active: u64) -> (u64, [u32; 64]) {
            let mut counts = [0u32; 64];
            for &m in masks {
                let eff = m & active;
                for (lane, slot) in counts.iter_mut().enumerate() {
                    if ((eff >> lane) & 1) != 0 {
                        *slot = slot.saturating_add(1);
                    }
                }
            }
            let mut surv = 0u64;
            for (lane, &c) in counts.iter().enumerate() {
                if ((active >> lane) & 1) != 0 && c <= thresh {
                    surv |= 1u64 << lane;
                }
            }
            (surv, counts)
        }

        let mut seed = 0xB9A7_C5A6_4000_2026u64;
        for _ in 0..16 {
            let mut doc = [0u64; 8];
            let mut q = [0u64; 8];
            for i in 0..8 {
                doc[i] = splitmix64(&mut seed);
                q[i] = splitmix64(&mut seed) & splitmix64(&mut seed);
            }
            assert_eq!(
                sig512_missing_bits_words(&doc, &q),
                sig512_missing_bits_words_scalar(&doc, &q)
            );
        }

        for &len in &[0usize, 1, 3, 4, 5, 15, 31, 32, 33, 63, 64, 65, 131] {
            let alt: Vec<u64> = (0..len)
                .map(|i| {
                    if i % 2 == 0 {
                        0xAAAA_AAAA_AAAA_AAAAu64
                    } else {
                        0x5555_5555_5555_5555u64
                    }
                })
                .collect();
            for &thresh in &[0u32, 1, 7, 30, 31, 32, 33, 62, 63, 64, 95] {
                for &active in &[0u64, 1u64, 0xF0F0_0F0F_A5A5_5A5Au64, u64::MAX] {
                    let (ref_s, ref_c) = scalar_sieve_ref(&alt, thresh, active);
                    assert_eq!(csa64_horizon_sieve(&alt, thresh, active), ref_s);
                    let mut csa = Csa64HorizonSieve::new();
                    let _ = csa.sieve(&alt, None, active);
                    assert_eq!(csa.decode_counts(), ref_c);
                    assert_eq!(csa.survivors_within(thresh, active), ref_s);
                    let ref_tot: u64 = ref_c.iter().map(|&c| u64::from(c)).sum();
                    assert_eq!(csa.total_violations(active), ref_tot);
                }
            }
        }

        for trial in 0..24usize {
            let num_rows = (splitmix64(&mut seed) as usize % 96) + 1;
            let words_per_row = (trial % 9) + 1;
            let mut matrix = vec![0u64; num_rows * words_per_row];
            for slot in &mut matrix {
                *slot = splitmix64(&mut seed) & splitmix64(&mut seed);
            }
            let active_vec: Vec<u64> = (0..words_per_row).map(|_| splitmix64(&mut seed)).collect();
            for &thresh in &[0u32, 1, 15, 31, 32, 63, 64] {
                let mut surv_out = vec![0u64; words_per_row + 1];
                let pop = csa64_horizon_sieve_batch(
                    &matrix,
                    words_per_row,
                    thresh,
                    &active_vec,
                    &mut surv_out,
                );
                let mut ref_pop = 0u32;
                for col in 0..words_per_row {
                    let col_masks: Vec<u64> = (0..num_rows)
                        .map(|r| matrix[r * words_per_row + col])
                        .collect();
                    let (ref_s, _) = scalar_sieve_ref(&col_masks, thresh, active_vec[col]);
                    assert_eq!(surv_out[col], ref_s);
                    ref_pop += ref_s.count_ones();
                }
                assert_eq!(pop, ref_pop);
                assert_eq!(surv_out[words_per_row], 0);
            }
        }
    }

    #[test]
    fn occ3_tree_and_epoch_sparse_map_differential_oracle() {
        use alloc::collections::{BTreeMap, BTreeSet};

        let mut tree = Occ3Tree::new();
        let mut bset: BTreeSet<u32> = BTreeSet::new();
        let mut seed = 0x0CC3_7BEE_2026_1229u64;
        let next_rnd = |st: &mut u64| -> u64 {
            *st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = *st;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };

        for step in 0..800usize {
            let slot = (next_rnd(&mut seed) as u32) % (OCC3_SLOTS as u32);
            if step % 3 != 2 {
                tree.set(slot);
                bset.insert(slot);
            } else {
                tree.clear(slot);
                bset.remove(&slot);
            }
            assert_eq!(tree.min(), bset.first().copied());
            assert_eq!(tree.max(), bset.last().copied());
            let probe = (next_rnd(&mut seed) as u32) % (OCC3_SLOTS as u32);
            assert_eq!(tree.test(probe), bset.contains(&probe));
            assert_eq!(tree.next_from(probe), bset.range(probe..).next().copied());
        }

        // Fill a contiguous 130-slot run `[0..130)` and check `next_hole_from(0) == Some(130)`!
        tree.clear_all_fast();
        assert!(tree.is_empty());
        assert_eq!(tree.min(), None);
        for s in 0..130u32 {
            tree.set(s);
        }
        assert_eq!(tree.next_hole_from(0), Some(130));
        tree.clear(64);
        assert_eq!(tree.next_hole_from(0), Some(64));
        assert_eq!(tree.pop_min(), Some(0));
        assert_eq!(tree.min(), Some(1));

        // EpochSparseMap O(1) virtual reset & put_min_u32
        let mut sm = EpochSparseMap::with_capacity(16);
        let mut ref_m: BTreeMap<u64, u32> = BTreeMap::new();
        for epoch in 0..5 {
            sm.next_epoch();
            ref_m.clear();
            assert_eq!(sm.get(42), None);
            for _ in 0..60 {
                let k = next_rnd(&mut seed) % 32;
                let cost = (next_rnd(&mut seed) % 1000) as u32;
                let improved = ref_m.get(&k).is_none_or(|&old| cost < old);
                if improved {
                    ref_m.insert(k, cost);
                }
                assert_eq!(sm.put_min_u32(k, cost, epoch), improved);
                assert_eq!(sm.get(k).map(|v| (v >> 32) as u32), ref_m.get(&k).copied());
            }
        }
    }
}
