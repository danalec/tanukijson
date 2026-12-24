// SPDX-License-Identifier: AGPL-3.0-only

//! SIMD SwissTable open-addressed string interning hash index (`std`).
#[cfg(feature = "dom")]
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;
#[cfg(feature = "std")]
use core::hash::BuildHasher;
#[cfg(feature = "std")]
use std::collections::hash_map::RandomState;
#[cfg(feature = "std")]
use std::sync::OnceLock;
#[repr(C, align(8))]
#[derive(Clone, Copy)]
struct Slot {
    hash: u32,
    index: u32,
}
#[inline(always)]
const fn fold_hash32(hash: u64) -> u32 {
    (hash ^ (hash >> 32)) as u32
}
#[inline(always)]
const fn h2_of(h32: u32) -> u8 {
    ((h32 >> 25) as u8) & 0x7F
}
/// Pre-hashed lookup key for repeated `object_get_known` / `FlatArena::get_known` queries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KnownKey<'a> {
    pub(crate) key: &'a str,
    pub(crate) hash: u64,
}
impl<'a> KnownKey<'a> {
    pub fn new(key: &'a str) -> Self {
        Self {
            key,
            hash: hash_bytes(key.as_bytes()),
        }
    }
    pub fn as_str(&self) -> &'a str {
        self.key
    }
    pub fn hash(&self) -> u64 {
        self.hash
    }
}
impl<'a> From<&'a str> for KnownKey<'a> {
    fn from(key: &'a str) -> Self {
        Self::new(key)
    }
}
const GROUP_WIDTH: usize = 16;
const EMPTY_CTRL: u8 = 0xFF;
#[inline(always)]
unsafe fn match_group16(ctrl_ptr: *const u8, h2: u8) -> (u32, u32) {
    #[cfg(all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ))]
    {
        use crate::x86_arch::*;
        unsafe {
            let g = _mm_loadu_si128(ctrl_ptr as *const __m128i);
            let m = _mm_movemask_epi8(_mm_cmpeq_epi8(g, _mm_set1_epi8(h2 as i8))) as u32 & 0xFFFF;
            let e = _mm_movemask_epi8(g) as u32 & 0xFFFF;
            return (m, e);
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        use core::arch::aarch64::*;
        unsafe {
            let g = vld1q_u8(ctrl_ptr);
            let m_vec = vceqq_u8(g, vdupq_n_u8(h2));
            let e_vec = vceqq_u8(g, vdupq_n_u8(EMPTY_CTRL));
            let bit_mask: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
            let bm = vld1q_u8(bit_mask.as_ptr());
            let (mh, eh) = (vandq_u8(m_vec, bm), vandq_u8(e_vec, bm));
            let lo = vaddv_u8(vget_low_u8(mh)) as u32 | ((vaddv_u8(vget_high_u8(mh)) as u32) << 8);
            let emp = vaddv_u8(vget_low_u8(eh)) as u32 | ((vaddv_u8(vget_high_u8(eh)) as u32) << 8);
            return (lo, emp);
        }
    }
    #[allow(unreachable_code)]
    {
        let (mut m, mut e) = (0u32, 0u32);
        for i in 0..GROUP_WIDTH {
            let b = unsafe { *ctrl_ptr.add(i) };
            if b == h2 {
                m |= 1u32 << i;
            } else if b == EMPTY_CTRL {
                e |= 1u32 << i;
            }
        }
        (m, e)
    }
}
/// SIMD SwissTable hash index from strings to arena indices (`slots.len()` is a power of two or `0`).
#[derive(Clone, Default)]
pub(crate) struct StringIndex {
    ctrl: Vec<u8>,
    slots: Vec<Slot>,
    cap: usize,
    len: usize,
}
impl fmt::Debug for StringIndex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StringIndex")
            .field("len", &self.len)
            .field("slots", &self.cap)
            .finish()
    }
}
impl StringIndex {
    const MIN_SLOTS: usize = 16;
    #[cfg(feature = "dom")]
    #[inline]
    pub(crate) fn hash_of(&self, bytes: &[u8]) -> u64 {
        hash_bytes(bytes)
    }
    pub(crate) fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub(crate) fn reset_with_cap(&mut self, expected_entries: usize) {
        let want = Self::slots_for(expected_entries);
        if self.cap >= want && self.cap <= want.saturating_mul(4) {
            self.ctrl.fill(EMPTY_CTRL);
        } else {
            self.ctrl.clear();
            self.ctrl.resize(want + GROUP_WIDTH, EMPTY_CTRL);
            self.slots.clear();
            self.slots.resize(
                want,
                Slot {
                    hash: 0,
                    index: u32::MAX,
                },
            );
            self.cap = want;
        }
        self.len = 0;
    }
    #[cfg(all(test, feature = "dom"))]
    pub(crate) fn reserve(&mut self, n: usize) {
        let want = self.len.saturating_add(n);
        if want > (self.cap * 7) / 8 {
            self.rehash(Self::slots_for(want));
        }
    }
    fn slots_for(n: usize) -> usize {
        ((n.saturating_mul(8) / 7).saturating_add(1))
            .clamp(Self::MIN_SLOTS, 1usize << (usize::BITS - 2))
            .next_power_of_two()
    }
    #[inline(always)]
    unsafe fn set_ctrl(&mut self, slot: usize, byte: u8) {
        unsafe {
            *self.ctrl.get_unchecked_mut(slot) = byte;
            if slot < GROUP_WIDTH {
                *self.ctrl.get_unchecked_mut(self.cap + slot) = byte;
            }
        }
    }
    #[cold]
    #[inline(never)]
    fn rehash(&mut self, cap: usize) {
        let old_cap = self.cap;
        let old_ctrl = core::mem::replace(&mut self.ctrl, vec![EMPTY_CTRL; cap + GROUP_WIDTH]);
        let old_slots = core::mem::replace(
            &mut self.slots,
            vec![
                Slot {
                    hash: 0,
                    index: u32::MAX
                };
                cap
            ],
        );
        self.cap = cap;
        self.len = 0;
        for i in 0..old_cap {
            if (old_ctrl[i] & 0x80) == 0 {
                let s = old_slots[i];
                self.place32(s.hash, s.index);
            }
        }
    }
    #[inline(always)]
    fn mask(&self) -> usize {
        debug_assert!(self.cap >= GROUP_WIDTH && self.cap.is_power_of_two());
        self.cap - 1
    }
    #[inline]
    fn find_first_empty(&self, h32: u32) -> usize {
        let (mask, mut pos, mut step) = (self.mask(), (h32 as usize) & self.mask(), 0usize);
        loop {
            let (_, emp) = unsafe { match_group16(self.ctrl.as_ptr().add(pos), 0) };
            if emp != 0 {
                return (pos + emp.trailing_zeros() as usize) & mask;
            }
            step += GROUP_WIDTH;
            pos = (pos + step) & mask;
        }
    }
    #[inline]
    fn place32(&mut self, hash32: u32, index: u32) {
        let slot = self.find_first_empty(hash32);
        unsafe {
            self.set_ctrl(slot, h2_of(hash32));
            *self.slots.get_unchecked_mut(slot) = Slot {
                hash: hash32,
                index,
            };
        }
        self.len += 1;
    }
    #[inline(always)]
    pub(crate) fn lookup_with<'a, F>(&self, hash: u64, probe: &[u8], get: F) -> Option<usize>
    where
        F: Fn(usize) -> &'a [u8],
    {
        if self.is_empty() {
            return None;
        }
        let h32 = fold_hash32(hash);
        let h2 = h2_of(h32);
        let (mask, mut pos, mut step) = (self.mask(), (h32 as usize) & self.mask(), 0usize);
        loop {
            let (mut matches, emp) = unsafe { match_group16(self.ctrl.as_ptr().add(pos), h2) };
            while matches != 0 {
                let bit = matches.trailing_zeros() as usize;
                let slot = (pos + bit) & mask;
                let entry = unsafe { *self.slots.get_unchecked(slot) };
                let idx = entry.index as usize;
                if entry.hash == h32 && get(idx) == probe {
                    return Some(idx);
                }
                matches &= matches - 1;
            }
            if emp != 0 {
                return None;
            }
            step += GROUP_WIDTH;
            pos = (pos + step) & mask;
        }
    }
    #[inline(always)]
    pub(crate) fn intern_with<'a, F>(
        &mut self,
        hash: u64,
        probe: &[u8],
        next_idx: usize,
        get: F,
    ) -> (usize, bool)
    where
        F: Fn(usize) -> &'a [u8],
    {
        if (self.len + 1) > (self.cap * 7) / 8 {
            self.rehash(Self::slots_for(self.len + 1));
        }
        let h32 = fold_hash32(hash);
        let h2 = h2_of(h32);
        let (mask, mut pos, mut step) = (self.mask(), (h32 as usize) & self.mask(), 0usize);
        loop {
            let (mut matches, emp) = unsafe { match_group16(self.ctrl.as_ptr().add(pos), h2) };
            while matches != 0 {
                let bit = matches.trailing_zeros() as usize;
                let slot = (pos + bit) & mask;
                let entry = unsafe { *self.slots.get_unchecked(slot) };
                let idx = entry.index as usize;
                if entry.hash == h32 && get(idx) == probe {
                    return (idx, true);
                }
                matches &= matches - 1;
            }
            if emp != 0 {
                let slot = (pos + emp.trailing_zeros() as usize) & mask;
                unsafe {
                    self.set_ctrl(slot, h2);
                    *self.slots.get_unchecked_mut(slot) = Slot {
                        hash: h32,
                        index: next_idx as u32,
                    };
                }
                self.len += 1;
                return (next_idx, false);
            }
            step += GROUP_WIDTH;
            pos = (pos + step) & mask;
        }
    }
    #[cfg(feature = "dom")]
    #[inline]
    pub(crate) fn lookup(&self, hash: u64, probe: &str, strings: &[String]) -> Option<usize> {
        self.lookup_with(hash, probe.as_bytes(), |i| strings[i].as_bytes())
    }
    #[cfg(all(test, feature = "dom"))]
    #[inline]
    pub(crate) fn insert(&mut self, hash: u64, index: usize) {
        if (self.len + 1) > (self.cap * 7) / 8 {
            self.rehash(Self::slots_for(self.len + 1));
        }
        self.place32(fold_hash32(hash), index as u32);
    }
}
const MIX_A: u64 = 0x9E37_79B9_7F4A_7C15;
const MIX_B: u64 = 0xC2B2_AE3D_27D4_EB4F;
#[cfg(feature = "std")]
static SEEDS: OnceLock<(u64, u64)> = OnceLock::new();
#[cfg(feature = "std")]
#[inline]
pub(crate) fn process_seeds() -> (u64, u64) {
    *SEEDS.get_or_init(|| {
        let rs = RandomState::new();
        (rs.hash_one(MIX_A) | 1, rs.hash_one(MIX_B) | 1)
    })
}
#[cfg(not(feature = "std"))]
#[inline]
pub(crate) fn process_seeds() -> (u64, u64) {
    (MIX_A, MIX_B)
}
#[inline(always)]
fn read_tail_u64(rest: &[u8]) -> u64 {
    let n = rest.len();
    unsafe {
        if n >= 4 {
            let lo = u32::from_le_bytes((rest.as_ptr() as *const [u8; 4]).read_unaligned());
            let hi =
                u32::from_le_bytes((rest.as_ptr().add(n - 4) as *const [u8; 4]).read_unaligned());
            return u64::from(lo) | (u64::from(hi) << ((n - 4) * 8));
        }
        let mut v = if n >= 2 {
            u64::from(u16::from_le_bytes(
                (*rest.get_unchecked(0), *rest.get_unchecked(1)).into(),
            ))
        } else {
            0
        };
        if (n & 1) != 0 {
            v |= u64::from(*rest.get_unchecked(n - 1)) << ((n - 1) * 8);
        }
        v
    }
}
#[cfg(all(
    any(target_arch = "x86_64", target_arch = "x86"),
    target_feature = "sse2"
))]
#[target_feature(enable = "aes")]
unsafe fn hash_aes_x86(bytes: &[u8], seed_a: u64, seed_b: u64) -> u64 {
    use crate::x86_arch::*;
    unsafe {
        let key = _mm_set_epi64x(seed_a as i64, seed_b as i64);
        let mut state = _mm_aesenc_si128(_mm_set_epi64x(bytes.len() as i64, seed_a as i64), key);
        let (mut p, mut rem) = (bytes.as_ptr(), bytes.len());
        while rem >= 16 {
            let blk = _mm_loadu_si128(p as *const __m128i);
            state = _mm_aesenc_si128(state, blk);
            p = p.add(16);
            rem -= 16;
        }
        if rem != 0 {
            let tail = _mm_loadu_si128(bytes.as_ptr().add(bytes.len() - 16) as *const __m128i);
            state = _mm_aesenc_si128(state, tail);
        }
        state = _mm_aesenc_si128(state, key);
        state = _mm_aesenc_si128(state, key);
        #[cfg(target_arch = "x86_64")]
        let (lo, hi) = (
            _mm_cvtsi128_si64(state) as u64,
            _mm_cvtsi128_si64(_mm_unpackhi_epi64(state, state)) as u64,
        );
        #[cfg(target_arch = "x86")]
        let [lo, hi]: [u64; 2] = core::mem::transmute(state);
        lo ^ hi
    }
}
/// Fast SIMD/AES/multiply-xor-fold hash of `bytes` using explicit `seeds`.
///
/// When `AES == true`, callers on x86/x86_64 must already execute inside a function with
/// `#[target_feature(enable = "aes")]` so the AES-NI kernel inlines without per-call CPUID.
#[inline(always)]
pub(crate) fn hash_bytes_seeded_mode<const AES: bool>(
    bytes: &[u8],
    (seed_a, seed_b): (u64, u64),
) -> u64 {
    let n = bytes.len();
    if n <= 8 {
        let w = if n == 8 {
            u64::from_le(unsafe { (bytes.as_ptr() as *const u64).read_unaligned() })
        } else if n > 0 {
            read_tail_u64(bytes)
        } else {
            0
        };
        return mix(w ^ seed_a, (n as u64).wrapping_mul(MIX_B) ^ seed_b);
    }
    if n <= 16 {
        let lo = u64::from_le(unsafe { (bytes.as_ptr() as *const u64).read_unaligned() });
        let hi =
            u64::from_le(unsafe { (bytes.as_ptr().add(n - 8) as *const u64).read_unaligned() });
        return finish(
            mix(lo ^ seed_a, hi ^ seed_b) ^ (n as u64).wrapping_mul(MIX_B),
            seed_a,
            seed_b,
        );
    }
    #[cfg(all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ))]
    if AES {
        return unsafe { hash_aes_x86(bytes, seed_a, seed_b) };
    }
    let (mut hash, mut p, mut rem) = (seed_a ^ (n as u64).wrapping_mul(seed_b), bytes.as_ptr(), n);
    while rem >= 8 {
        let word = u64::from_le(unsafe { (p as *const u64).read_unaligned() });
        hash = mix(hash ^ word, seed_b);
        p = unsafe { p.add(8) };
        rem -= 8;
    }
    if rem != 0 {
        hash = mix(
            hash ^ read_tail_u64(unsafe { core::slice::from_raw_parts(p, rem) }),
            (rem as u64) ^ seed_a,
        );
    }
    finish(hash, seed_a, seed_b)
}
/// Fast SIMD/AES/multiply-xor-fold hash of `bytes` using explicit `seeds`.
#[inline(always)]
pub(crate) fn hash_bytes_seeded(bytes: &[u8], seeds: (u64, u64)) -> u64 {
    #[cfg(all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ))]
    if bytes.len() > 16 && crate::detect::aes() {
        return hash_bytes_seeded_mode::<true>(bytes, seeds);
    }
    hash_bytes_seeded_mode::<false>(bytes, seeds)
}
/// Fast 128-bit multiply-xor-fold hash of `bytes` using process-wide seeds.
#[inline]
pub(crate) fn hash_bytes(bytes: &[u8]) -> u64 {
    hash_bytes_seeded(bytes, process_seeds())
}
#[inline(always)]
fn mix(x: u64, y: u64) -> u64 {
    let full = (x as u128).wrapping_mul(y as u128);
    (full as u64) ^ ((full >> 64) as u64)
}
#[inline(always)]
fn finish(mut hash: u64, seed_a: u64, seed_b: u64) -> u64 {
    hash ^= hash >> 32;
    hash = hash.wrapping_mul(seed_a);
    hash ^= hash >> 29;
    hash = hash.wrapping_mul(seed_b);
    hash ^ (hash >> 32)
}
#[cfg(all(test, feature = "dom"))]
mod tests {
    use super::StringIndex;
    use std::collections::{HashMap, HashSet};
    #[cfg(feature = "dom")]
    use std::string::String;
    use std::vec::Vec;
    #[cfg(test)]
    impl StringIndex {
        fn new() -> Self {
            Self::default()
        }
        fn len(&self) -> usize {
            self.len
        }
        fn slots_len(&self) -> usize {
            self.cap
        }
    }
    fn keys(n: usize) -> Vec<String> {
        (0..n).map(|i| format!("key_{i:06}")).collect()
    }
    fn build(keys: &[String]) -> (StringIndex, Vec<String>) {
        let mut index = StringIndex::new();
        let strings: Vec<_> = keys
            .iter()
            .enumerate()
            .map(|(i, k)| {
                index.insert(index.hash_of(k.as_bytes()), i);
                k.clone()
            })
            .collect();
        (index, strings)
    }
    #[test]
    fn lookup_growth_and_collisions() {
        for n in [1_000usize, 20_000] {
            let ks = keys(n);
            let (idx, ss) = build(&ks);
            assert_eq!(idx.len(), ks.len());
            for (i, k) in ks.iter().enumerate() {
                assert_eq!(idx.lookup(idx.hash_of(k.as_bytes()), k, &ss), Some(i));
            }
        }
        let (i64, s64) = build(&keys(64));
        for m in ["", "key", "key_000064", "KEY_000001", "key_000001 "] {
            assert_eq!(i64.lookup(i64.hash_of(m.as_bytes()), m, &s64), None);
        }
        let ks2k = keys(2_000);
        let o: HashMap<&str, usize> = ks2k
            .iter()
            .enumerate()
            .map(|(i, k)| (k.as_str(), i))
            .collect();
        let (i2k, s2k) = build(&ks2k);
        assert_eq!(i2k.len(), o.len());
        for (k, w) in &o {
            assert_eq!(i2k.lookup(i2k.hash_of(k.as_bytes()), k, &s2k), Some(*w));
        }
        let used: HashSet<u64> = keys(4096)
            .iter()
            .map(|k| i2k.hash_of(k.as_bytes()) & 0xFFF)
            .collect();
        assert!(used.len() > 2_000, "buckets={}", used.len());
    }
    #[test]
    fn hash_collisions_load_factor_and_cross_thread() {
        let (mut idx, mut ss) = (StringIndex::new(), Vec::new());
        let kw = [
            "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta",
        ];
        for (i, k) in kw.iter().enumerate() {
            idx.insert(42, i);
            ss.push(String::from(*k));
            if i == 1 {
                assert_eq!(
                    (
                        idx.len(),
                        idx.lookup(42, "alpha", &ss),
                        idx.lookup(42, "beta", &ss),
                        idx.lookup(42, "gamma", &ss)
                    ),
                    (2, Some(0), Some(1), None)
                );
            }
        }
        assert!(
            idx.slots_len() > 8 && idx.len() == ss.len() && idx.lookup(42, "absent", &ss).is_none()
        );
        for (i, k) in ss.iter().enumerate() {
            assert_eq!(idx.lookup(42, k, &ss), Some(i));
        }
        let (mut half, mut hs) = (StringIndex::new(), Vec::new());
        for (i, k) in keys(500).into_iter().enumerate() {
            half.insert(half.hash_of(k.as_bytes()), i);
            hs.push(k);
            assert!(half.len() * 8 <= half.slots_len() * 7);
        }
        let mut res = StringIndex::new();
        res.reserve(1_000);
        assert!(res.slots_len() >= 1_024 && res.len() * 8 <= res.slots_len() * 7);
        #[cfg(feature = "std")]
        {
            let mut arena = crate::value::Arena::new();
            arena.intern(String::from("alpha"));
            arena.intern(String::from("beta"));
            let r = std::thread::spawn(move || {
                let b = arena.strings().len();
                let (f, s) = (
                    arena.intern(String::from("alpha")),
                    arena.intern(String::from("alpha")),
                );
                assert_eq!(f, s);
                (f, b, arena.strings().len())
            })
            .join()
            .unwrap();
            assert_eq!(r, (0, 2, 2));
        }
    }
}
