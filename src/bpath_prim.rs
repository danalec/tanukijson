// SPDX-License-Identifier: Apache-2.0

//! Zero-dependency primitives distilled from `bpath` / `bpath-simd` v0.2:
//!
//! - [`GenStamp`]: $O(1)$-reset generation-stamped SoA array (`sparse_gen_equiv`, zero `O(n)` clears)
//! - [`GenPosTable`]: generation-stamped 64-bit SWAR `(epoch_u32 << 32) | pos_u32` dedup table
//! - [`fast_push`] / [`fast_extend_bytes`] / [`vec_reserve_cold`]: `#[cold]`-outlined slow-path vector growth
//! - [`SmallBuf`]: zero-allocation stack-resident small buffer (`LmVec` pattern) with heap spill
//! - [`f64_to_ord64`] / [`ord64_to_f64`] / [`pos_f64_to_ord64`] / [`f32_to_ord32`]: branchless IEEE-754 total-order bijections
//! - [`Heap4`]: SoA 4-ary min-heap with branchless 4-child tournament
//! - [`SwarBucketArena`]: `Dial2`-style flat 64-bit SWAR `(next_u32 << 32) | payload_u32` bucket chains
//! - [`coalesce_extents_dag`]: exact $O(m)$ Monge shortest-path DAG coalescer for I/O extents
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
}

#[inline(always)]
#[allow(dead_code)]
unsafe fn min4_u64(ptr: *const u64, c1: usize) -> (usize, u64) {
    // Branchless 2-level SWAR tournament (compiles to 3 cmov pairs on x86_64/aarch64 with zero
    // GP->XMM domain crossing and matches bpath's Heap4 fast path).
    unsafe {
        let (d0, d1, d2, d3) = (*ptr, *ptr.add(1), *ptr.add(2), *ptr.add(3));
        let (b01, m01) = if d1 < d0 { (c1 + 1, d1) } else { (c1, d0) };
        let (b23, m23) = if d3 < d2 { (c1 + 3, d3) } else { (c1 + 2, d2) };
        if m23 < m01 { (b23, m23) } else { (b01, m01) }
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
/// $\text{gap}_k - \alpha$ where $\text{gap}_k = a_k - b_{k-1}$! Therefore a split at $k$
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
        // Because prefix max_end is monotonic within sorted extents, f(i) = dp[i] - a_i is independent of j!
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

        // Zero alpha (InMemory/Mmap) never merges gaps > 0
        let ext = [(0, 100), (30_000, 30_100), (60_000, 60_100)];
        assert_eq!(
            coalesce_extents_dag(&ext, 0, 1 << 20),
            vec![(0, 1), (1, 2), (2, 3)]
        );
        // Large alpha merges when span <= max_unit
        assert_eq!(coalesce_extents_dag(&ext, 64_000, 1 << 20), vec![(0, 3)]);
        // Enforces max_unit optimally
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

        // SmallBuf stack path, pop, spill-to-heap, and drop safety with String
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
    }
}
