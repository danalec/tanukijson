// SPDX-License-Identifier: AGPL-3.0-only

//! Tesla Valve JSON pack format and unit planner.
use super::ngram::JsonSig512;
crate::x86_sse2! { use crate::detect; }
use std::{collections::BTreeMap, string::String, vec::Vec};
pub const PACK_MAGIC: &[u8; 8] = b"JTKTVP01";
pub const MANIFEST_MAGIC_V1: &[u8; 8] = b"JTKTVM01";
pub const MANIFEST_MAGIC: &[u8; 8] = b"JTKTVM02";
pub const FORMAT_VERSION: u32 = 1;
pub const MANIFEST_VERSION: u32 = 2;
pub const DEFAULT_PACK_SIZE: u64 = 16 * 1024 * 1024;
pub const DEFAULT_BLOCK_BYTES: usize = 64 * 1024;
pub const UNIT_BYTES: u32 = 1 << 20;
pub const MAX_EXTENT_GAP: u32 = 64 * 1024;
const CRC32_TABLES: [[u32; 256]; 8] = {
    let (mut tables, mut i) = ([[0u32; 256]; 8], 0usize);
    while i < 256 {
        let (mut c, mut j) = (i as u32, 0);
        while j < 8 {
            c = if c & 1 != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
            j += 1;
        }
        tables[0][i] = c;
        i += 1;
    }
    let mut t = 1usize;
    while t < 8 {
        let mut i = 0usize;
        while i < 256 {
            let p = tables[t - 1][i];
            tables[t][i] = (p >> 8) ^ tables[0][(p & 0xFF) as usize];
            i += 1;
        }
        t += 1;
    }
    tables
};
#[inline(always)]
fn crc32_slice_by_8_raw(mut crc: u32, bytes: &[u8]) -> u32 {
    let (chunks, rest) = bytes.as_chunks::<8>();
    for &c in chunks {
        let (lo, hi) = (
            u32::from_le_bytes([c[0], c[1], c[2], c[3]]) ^ crc,
            u32::from_le_bytes([c[4], c[5], c[6], c[7]]),
        );
        crc = CRC32_TABLES[7][(lo & 0xFF) as usize]
            ^ CRC32_TABLES[6][((lo >> 8) & 0xFF) as usize]
            ^ CRC32_TABLES[5][((lo >> 16) & 0xFF) as usize]
            ^ CRC32_TABLES[4][((lo >> 24) & 0xFF) as usize]
            ^ CRC32_TABLES[3][(hi & 0xFF) as usize]
            ^ CRC32_TABLES[2][((hi >> 8) & 0xFF) as usize]
            ^ CRC32_TABLES[1][((hi >> 16) & 0xFF) as usize]
            ^ CRC32_TABLES[0][((hi >> 24) & 0xFF) as usize];
    }
    rest.iter()
        .for_each(|&b| crc = CRC32_TABLES[0][((crc ^ u32::from(b)) & 0xFF) as usize] ^ (crc >> 8));
    !crc
}
crate::x86_sse2! {
#[target_feature(enable = "pclmulqdq,sse4.1")]
unsafe fn crc32_pclmul(bytes: &[u8]) -> u32 {
    use crate::x86_arch::*;
    unsafe {
        let (k12, k34) = (_mm_set_epi64x(0x1_C6E4_1596, 0x1_5444_2BD4), _mm_set_epi64x(0x0_CCAA_009E, 0x1_7519_97D0));
        let (mut p, mut len) = (bytes.as_ptr(), bytes.len());
        let f16 = |x: __m128i, y: __m128i, k: __m128i| _mm_xor_si128(_mm_xor_si128(_mm_clmulepi64_si128::<0x00>(x, k), _mm_clmulepi64_si128::<0x11>(x, k)), y);
        let mut x0 = _mm_xor_si128(_mm_loadu_si128(p as _), _mm_set_epi32(0, 0, 0, -1));
        let (mut x1, mut x2, mut x3) = (_mm_loadu_si128(p.add(16) as _), _mm_loadu_si128(p.add(32) as _), _mm_loadu_si128(p.add(48) as _));
        p = p.add(64); len -= 64;
        while len >= 64 {
            x0 = f16(x0, _mm_loadu_si128(p as _), k12); x1 = f16(x1, _mm_loadu_si128(p.add(16) as _), k12);
            x2 = f16(x2, _mm_loadu_si128(p.add(32) as _), k12); x3 = f16(x3, _mm_loadu_si128(p.add(48) as _), k12);
            p = p.add(64); len -= 64;
        }
        x0 = f16(f16(f16(x0, x1, k34), x2, k34), x3, k34);
        while len >= 16 { x0 = f16(x0, _mm_loadu_si128(p as _), k34); p = p.add(16); len -= 16; }
        let (m32, mu) = (_mm_set_epi32(0, 0, 0, -1), _mm_set_epi64x(0x1_DB71_0641, 0x1_F701_1641));
        let x = _mm_xor_si128(_mm_clmulepi64_si128::<0x10>(x0, k34), _mm_srli_si128::<8>(x0));
        let x = _mm_xor_si128(_mm_clmulepi64_si128::<0x00>(_mm_and_si128(x, m32), _mm_set_epi64x(0, 0x1_63CD_6124)), _mm_srli_si128::<4>(x));
        let t1 = _mm_clmulepi64_si128::<0x00>(_mm_and_si128(x, m32), mu);
        let t2 = _mm_clmulepi64_si128::<0x10>(_mm_and_si128(t1, m32), mu);
        let mut crc = _mm_extract_epi32::<1>(_mm_xor_si128(x, t2)) as u32;
        (0..len).for_each(|i| crc = CRC32_TABLES[0][((crc ^ u32::from(*p.add(i))) & 0xFF) as usize] ^ (crc >> 8));
        !crc
    }
}
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,vpclmulqdq,pclmulqdq,sse4.1")]
unsafe fn crc32_vpclmul(bytes: &[u8]) -> u32 {
    use crate::x86_arch::*;
    unsafe {
        let (mut p, mut len) = (bytes.as_ptr(), bytes.len());
        let k12_128 = _mm_set_epi64x(0x1_C6E4_1596, 0x1_5444_2BD4);
        let k12_512 = _mm512_broadcast_i32x4(k12_128);
        let k34 = _mm_set_epi64x(0x0_CCAA_009E, 0x1_7519_97D0);
        let init = _mm512_set_epi32(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1);
        let mut z = _mm512_xor_si512(_mm512_loadu_si512(p as _), init);
        p = p.add(64);
        len -= 64;
        while len >= 64 {
            let t0 = _mm512_clmulepi64_epi128::<0x00>(z, k12_512);
            let t1 = _mm512_clmulepi64_epi128::<0x11>(z, k12_512);
            z = _mm512_xor_si512(_mm512_xor_si512(t0, t1), _mm512_loadu_si512(p as _));
            p = p.add(64);
            len -= 64;
        }
        let f16 = |x: __m128i, y: __m128i, k: __m128i| {
            _mm_xor_si128(
                _mm_xor_si128(
                    _mm_clmulepi64_si128::<0x00>(x, k),
                    _mm_clmulepi64_si128::<0x11>(x, k),
                ),
                y,
            )
        };
        let x0 = _mm512_castsi512_si128(z);
        let x1 = _mm512_extracti32x4_epi32::<1>(z);
        let x2 = _mm512_extracti32x4_epi32::<2>(z);
        let x3 = _mm512_extracti32x4_epi32::<3>(z);
        let mut acc = f16(f16(f16(x0, x1, k34), x2, k34), x3, k34);
        while len >= 16 {
            acc = f16(acc, _mm_loadu_si128(p as _), k34);
            p = p.add(16);
            len -= 16;
        }
        let (m32, mu) = (
            _mm_set_epi32(0, 0, 0, -1),
            _mm_set_epi64x(0x1_DB71_0641, 0x1_F701_1641),
        );
        let x = _mm_xor_si128(
            _mm_clmulepi64_si128::<0x10>(acc, k34),
            _mm_srli_si128::<8>(acc),
        );
        let x = _mm_xor_si128(
            _mm_clmulepi64_si128::<0x00>(_mm_and_si128(x, m32), _mm_set_epi64x(0, 0x1_63CD_6124)),
            _mm_srli_si128::<4>(x),
        );
        let t1 = _mm_clmulepi64_si128::<0x00>(_mm_and_si128(x, m32), mu);
        let t2 = _mm_clmulepi64_si128::<0x10>(_mm_and_si128(t1, m32), mu);
        let mut crc = _mm_extract_epi32::<1>(_mm_xor_si128(x, t2)) as u32;
        (0..len).for_each(|i| {
            crc = CRC32_TABLES[0][((crc ^ u32::from(*p.add(i))) & 0xFF) as usize] ^ (crc >> 8)
        });
        !crc
    }
}
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "crc")]
unsafe fn crc32_arm64(bytes: &[u8]) -> u32 {
    use core::arch::aarch64::*;
    let mut crc = 0xFFFF_FFFFu32;
    let (chunks, rest) = bytes.as_chunks::<8>();
    for &c in chunks {
        crc = __crc32d(crc, u64::from_le_bytes(c));
    }
    for &b in rest {
        crc = __crc32b(crc, b);
    }
    !crc
}
/// Compute IEEE 802.3 CRC32 over `bytes` using VPCLMULQDQ / PCLMULQDQ / ARM64 CRC or slice-by-8.
pub fn crc32_ieee(bytes: &[u8]) -> u32 {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if bytes.len() >= 128
        && detect::avx512f()
        && detect::vpclmulqdq()
        && detect::pclmulqdq()
        && detect::sse4_1()
    {
        return unsafe { crc32_vpclmul(bytes) };
    }
    #[cfg(all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ))]
    if bytes.len() >= 64 && detect::pclmulqdq() && detect::sse4_1() {
        return unsafe { crc32_pclmul(bytes) };
    }
    #[cfg(target_arch = "aarch64")]
    if crate::detect::aarch64_crc() {
        return unsafe { crc32_arm64(bytes) };
    }
    crc32_slice_by_8_raw(0xFFFF_FFFF, bytes)
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackHeader {
    pub pack_id: u32,
    pub doc_count: u32,
    pub content_len: u64,
    pub content_crc32: u32,
}
impl PackHeader {
    pub const SIZE: usize = 32;
    pub fn extend(&self, buf: &mut Vec<u8>) {
        buf.extend_from_slice(PACK_MAGIC);
        [FORMAT_VERSION, self.pack_id, self.doc_count]
            .iter()
            .for_each(|v| buf.extend_from_slice(&v.to_le_bytes()));
        buf.extend_from_slice(&self.content_len.to_le_bytes());
        buf.extend_from_slice(&self.content_crc32.to_le_bytes());
    }
    pub fn write_to(&self, dst: &mut [u8]) {
        debug_assert!(dst.len() >= Self::SIZE);
        dst[0..8].copy_from_slice(PACK_MAGIC);
        dst[8..12].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
        dst[12..16].copy_from_slice(&self.pack_id.to_le_bytes());
        dst[16..20].copy_from_slice(&self.doc_count.to_le_bytes());
        dst[20..28].copy_from_slice(&self.content_len.to_le_bytes());
        dst[28..32].copy_from_slice(&self.content_crc32.to_le_bytes());
    }
    pub fn decode(b: &[u8]) -> Result<Self, &'static str> {
        let mut c = Cursor(b);
        if c.take(8, "pack header truncated")? != PACK_MAGIC {
            return Err("invalid pack magic");
        }
        if c.u32("pack header truncated")? != FORMAT_VERSION {
            return Err("unsupported pack version");
        }
        let m = "pack header truncated";
        Ok(Self {
            pack_id: c.u32(m)?,
            doc_count: c.u32(m)?,
            content_len: c.u64(m)?,
            content_crc32: c.u32(m)?,
        })
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackRecord {
    pub pack_id: u32,
    pub filename: String,
    pub doc_count: u32,
    pub content_len: u64,
    pub content_crc32: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DocMeta {
    pub doc_id: u64,
    pub pack_id: u32,
    pub flags_and_pad: u32,
    pub offset: u64,
    pub length: u64,
}
const _: () = assert!(core::mem::size_of::<DocMeta>() == 32);
impl DocMeta {
    pub const FLAG_EMPTY: u32 = 1 << 0;
    pub const FLAG_DELETED: u32 = 1 << 1;
    pub const FLAG_PURE_ASCII: u32 = 1 << 2;
    pub const FLAG_NO_ESCAPES: u32 = 1 << 3;
    pub const FLAG_IS_OBJECT: u32 = 1 << 4;
    pub const FLAG_NDJSON_BLOCK: u32 = 1 << 5;
    pub const FLAG_VALIDATED_JSON: u32 = 1 << 6;
    pub const ENCODED_SIZE: usize = 32;
    pub const V1_ENCODED_SIZE: usize = 8 + 4 + 8 + 8 + 1 + 64;
    #[inline]
    pub const fn flags(&self) -> u32 {
        self.flags_and_pad & 0xFF
    }
    crate::impl_methods!(
        #[inline] pub fn is_empty(&self) -> bool => (self.flags_and_pad & Self::FLAG_EMPTY) != 0;
        #[inline] pub fn is_deleted(&self) -> bool => (self.flags_and_pad & Self::FLAG_DELETED) != 0;
        #[inline] pub fn is_pure_ascii(&self) -> bool => (self.flags_and_pad & Self::FLAG_PURE_ASCII) != 0;
        #[inline] pub fn has_no_escapes(&self) -> bool => (self.flags_and_pad & Self::FLAG_NO_ESCAPES) != 0;
        #[inline] pub fn is_object(&self) -> bool => (self.flags_and_pad & Self::FLAG_IS_OBJECT) != 0;
        #[inline] pub fn is_ndjson_block(&self) -> bool => (self.flags_and_pad & Self::FLAG_NDJSON_BLOCK) != 0;
        #[inline] pub fn is_validated_json(&self) -> bool => (self.flags_and_pad & Self::FLAG_VALIDATED_JSON) != 0;
    );
}
use crate::byte_scan::ByteCursor as Cursor;
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Manifest {
    pub packs: Vec<PackRecord>,
    pub docs_meta: Vec<DocMeta>,
    pub ngrams: Vec<JsonSig512>,
}
impl Manifest {
    pub fn encode(&self) -> Vec<u8> {
        let pb: usize = self
            .packs
            .iter()
            .map(|p| 22 + p.filename.len().min(u16::MAX as usize))
            .sum();
        let n = self.docs_meta.len().min(self.ngrams.len());
        let mut out =
            Vec::with_capacity(MANIFEST_MAGIC.len() + 16 + pb + n * (DocMeta::ENCODED_SIZE + 64));
        let p32 = |v: &mut Vec<u8>, x: u32| v.extend_from_slice(&x.to_le_bytes());
        let p64 = |v: &mut Vec<u8>, x: u64| v.extend_from_slice(&x.to_le_bytes());
        out.extend_from_slice(MANIFEST_MAGIC);
        p32(&mut out, MANIFEST_VERSION);
        p32(&mut out, self.packs.len() as u32);
        p64(&mut out, n as u64);
        for p in &self.packs {
            p32(&mut out, p.pack_id);
            p32(&mut out, p.doc_count);
            p64(&mut out, p.content_len);
            p32(&mut out, p.content_crc32);
            let nlen = p.filename.len().min(u16::MAX as usize) as u16;
            out.extend_from_slice(&nlen.to_le_bytes());
            out.extend_from_slice(&p.filename.as_bytes()[..nlen as usize]);
        }
        for d in &self.docs_meta[..n] {
            p64(&mut out, d.doc_id);
            p32(&mut out, d.pack_id);
            p32(&mut out, d.flags_and_pad);
            p64(&mut out, d.offset);
            p64(&mut out, d.length);
        }
        for sig in &self.ngrams[..n] {
            sig.into_words().iter().for_each(|&w| p64(&mut out, w));
        }
        out
    }
    pub fn decode(b: &[u8]) -> Result<Self, &'static str> {
        let (mut cur, trunc) = (Cursor(b), "manifest truncated");
        let magic = cur.take(8, trunc)?;
        let is_v1 = if magic == MANIFEST_MAGIC {
            false
        } else if magic == MANIFEST_MAGIC_V1 {
            true
        } else {
            return Err("invalid manifest magic");
        };
        let ver = cur.u32(trunc)?;
        if (is_v1 && ver != FORMAT_VERSION) || (!is_v1 && ver != MANIFEST_VERSION) {
            return Err("unsupported manifest version");
        }
        let n_packs = cur.u32(trunc)? as usize;
        let n_docs = usize::try_from(cur.u64(trunc)?).map_err(|_| "manifest doc count overflow")?;
        if cur.0.len()
            < n_packs
                .checked_mul(22)
                .ok_or("manifest pack count overflow")?
        {
            return Err("manifest pack records truncated");
        }
        let mut packs = Vec::with_capacity(n_packs);
        for _ in 0..n_packs {
            let msg = "manifest pack record truncated";
            let (pack_id, doc_count, content_len, content_crc32, nlen) = (
                cur.u32(msg)?,
                cur.u32(msg)?,
                cur.u64(msg)?,
                cur.u32(msg)?,
                cur.u16(msg)? as usize,
            );
            let fname = core::str::from_utf8(cur.take(nlen, "manifest pack filename truncated")?)
                .map_err(|_| "invalid pack filename UTF-8")?;
            packs.push(PackRecord {
                pack_id,
                filename: String::from(fname),
                doc_count,
                content_len,
                content_crc32,
            });
        }
        fn take_scaled<'a>(
            cur: &mut Cursor<'a>,
            n_docs: usize,
            sz: usize,
            msg: &'static str,
        ) -> Result<&'a [u8], &'static str> {
            let n = n_docs
                .checked_mul(sz)
                .ok_or("manifest doc count overflow")?;
            cur.take(n, msg)
        }
        let parse_sig = |raw: &[u8]| {
            let mut words = [0u64; 8];
            words
                .iter_mut()
                .zip(raw.as_chunks::<8>().0)
                .for_each(|(s, w)| *s = u64_le(w));
            JsonSig512::from_words(words)
        };
        let (docs_meta, ngrams) = if is_v1 {
            let doc_bytes = take_scaled(
                &mut cur,
                n_docs,
                DocMeta::V1_ENCODED_SIZE,
                "manifest doc records truncated",
            )?;
            let mut docs_meta = Vec::with_capacity(n_docs);
            let mut ngrams = Vec::with_capacity(n_docs);
            for c in doc_bytes.as_chunks::<{ DocMeta::V1_ENCODED_SIZE }>().0 {
                docs_meta.push(DocMeta {
                    doc_id: u64_le(&c[0..8]),
                    pack_id: u32_le(&c[8..12]),
                    flags_and_pad: u32::from(c[28]),
                    offset: u64_le(&c[12..20]),
                    length: u64_le(&c[20..28]),
                });
                ngrams.push(parse_sig(&c[29..]));
            }
            (docs_meta, ngrams)
        } else {
            let meta_bytes = take_scaled(
                &mut cur,
                n_docs,
                DocMeta::ENCODED_SIZE,
                "manifest doc records truncated",
            )?;
            let ng_bytes = take_scaled(&mut cur, n_docs, 64, "manifest ngram records truncated")?;
            let mut docs_meta = Vec::with_capacity(n_docs);
            let mut ngrams = Vec::with_capacity(n_docs);
            for c in meta_bytes.as_chunks::<{ DocMeta::ENCODED_SIZE }>().0 {
                docs_meta.push(DocMeta {
                    doc_id: u64_le(&c[0..8]),
                    pack_id: u32_le(&c[8..12]),
                    flags_and_pad: u32_le(&c[12..16]),
                    offset: u64_le(&c[16..24]),
                    length: u64_le(&c[24..32]),
                });
            }
            for c in ng_bytes.as_chunks::<64>().0 {
                ngrams.push(parse_sig(c));
            }
            (docs_meta, ngrams)
        };
        Ok(Self {
            packs,
            docs_meta,
            ngrams,
        })
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Unit {
    pub pack: u32,
    pub first: u32,
    pub last: u32,
    pub start: u64,
    pub len: u64,
}
#[inline]
fn sig_words_at(ngrams: &[JsonSig512], i: u32) -> &[u64; 8] {
    ngrams[i as usize].as_words()
}
pub fn prune_by_ngram(
    active: Vec<u32>,
    ngrams: &[JsonSig512],
    query: Option<&JsonSig512>,
) -> (Vec<u32>, usize) {
    match query {
        Some(q) => prune_by_ngram_any_soa(active, ngrams, core::slice::from_ref(q)),
        None => (active, 0),
    }
}
pub fn prune_by_ngram_any_soa(
    active: Vec<u32>,
    ngrams: &[JsonSig512],
    queries: &[JsonSig512],
) -> (Vec<u32>, usize) {
    super::ngram::prune_active_sigs(active, queries, |i| sig_words_at(ngrams, i))
}
pub fn prune_by_ngram_conj_soa(
    active: Vec<u32>,
    ngrams: &[JsonSig512],
    queries: &[JsonSig512],
) -> (Vec<u32>, usize) {
    super::ngram::prune_by_ngram_conj(active, queries, |i| sig_words_at(ngrams, i))
}
/// Prune `active` doc/block indices keeping those matching at least `min_matched` out of
/// `queries.len()` 512-bit query signatures via 64-lane vertical `CSA64` Carry-Save sieving.
pub fn prune_by_ngram_quorum_soa(
    active: Vec<u32>,
    ngrams: &[JsonSig512],
    queries: &[JsonSig512],
    min_matched: usize,
) -> (Vec<u32>, usize) {
    super::ngram::prune_by_ngram_quorum(active, queries, min_matched, |i| sig_words_at(ngrams, i))
}
/// Prune `active` doc/block indices keeping those missing at most `max_missing_bits` from `query`.
pub fn prune_by_ngram_fuzzy_soa(
    active: Vec<u32>,
    ngrams: &[JsonSig512],
    query: &JsonSig512,
    max_missing_bits: u32,
) -> (Vec<u32>, usize) {
    super::ngram::prune_by_ngram_fuzzy(active, query, max_missing_bits, |i| sig_words_at(ngrams, i))
}
pub fn cut_units(files: &[u32], bounds: &[u32], meta: &[DocMeta]) -> Vec<Unit> {
    cut_units_with_gap(files, bounds, meta, u64::from(MAX_EXTENT_GAP))
}

/// Partition surviving sorted doc indices per pack into I/O [`Unit`]s using exact $O(m)$
/// shortest-path DAG coalescing parameterized by backend syscall gap threshold `alpha_gap`.
pub(crate) fn cut_units_with_gap(
    files: &[u32],
    bounds: &[u32],
    meta: &[DocMeta],
    alpha_gap: u64,
) -> Vec<Unit> {
    let mut units = Vec::with_capacity(bounds.len());
    let mut extents = Vec::new();
    for (p, w) in bounds.windows(2).enumerate() {
        let (from, to) = (w[0] as usize, w[1] as usize);
        if from >= to {
            continue;
        }
        extents.clear();
        extents.reserve(to - from);
        for &di in &files[from..to] {
            let f = &meta[di as usize];
            extents.push((f.offset, f.offset.saturating_add(f.length)));
        }
        let groups =
            crate::bpath_prim::coalesce_extents_dag(&extents, alpha_gap, u64::from(UNIT_BYTES));
        for (gf, gl) in groups {
            let start = extents[gf].0;
            let mut end = start;
            for &(_, e) in &extents[gf..gl] {
                end = end.max(e);
            }
            units.push(Unit {
                pack: p as u32,
                first: (from + gf) as u32,
                last: (from + gl) as u32,
                start,
                len: end.saturating_sub(start),
            });
        }
    }
    units
}
pub struct PackPlan {
    pub files: Vec<u32>,
    pub bounds: Vec<u32>,
    pub units: Vec<Unit>,
}
impl PackPlan {
    pub fn build(manifest: &Manifest, active: &[u32]) -> Self {
        Self::build_with_gap(manifest, active, u64::from(MAX_EXTENT_GAP))
    }

    pub(crate) fn build_with_gap(manifest: &Manifest, active: &[u32], alpha_gap: u64) -> Self {
        let np = manifest.packs.len();
        let dense = manifest
            .packs
            .iter()
            .enumerate()
            .all(|(i, p)| p.pack_id as usize == i);
        let map = (!dense).then(|| {
            manifest
                .packs
                .iter()
                .enumerate()
                .map(|(pos, p)| (p.pack_id, pos as u32))
                .collect::<BTreeMap<_, _>>()
        });
        let lookup = |pid: u32| {
            map.as_ref().map_or_else(
                || ((pid as usize) < np).then_some(pid as usize),
                |m| m.get(&pid).map(|&pos| pos as usize),
            )
        };
        let (mut counts, mut bounds) = (std::vec![0u32; np], std::vec![0u32; np + 1]);
        active
            .iter()
            .filter_map(|&di| lookup(manifest.docs_meta[di as usize].pack_id))
            .for_each(|pos| counts[pos] += 1);
        (0..np).for_each(|i| bounds[i + 1] = bounds[i] + counts[i]);
        let (mut files, mut fill, mut prev_off, mut sorted) = (
            std::vec![0u32; bounds[np] as usize],
            bounds[..np].to_vec(),
            std::vec![0u64; np],
            std::vec![true; np],
        );
        for &di in active {
            if let Some(pos) = lookup(manifest.docs_meta[di as usize].pack_id) {
                let off = manifest.docs_meta[di as usize].offset;
                if off < prev_off[pos] {
                    sorted[pos] = false;
                }
                prev_off[pos] = off;
                files[fill[pos] as usize] = di;
                fill[pos] += 1;
            }
        }
        for (pos, w) in bounds.windows(2).enumerate() {
            if !sorted[pos] {
                files[w[0] as usize..w[1] as usize]
                    .sort_unstable_by_key(|&di| manifest.docs_meta[di as usize].offset);
            }
        }
        let units = cut_units_with_gap(&files, &bounds, &manifest.docs_meta, alpha_gap);
        Self {
            files,
            bounds,
            units,
        }
    }
}
pub fn merge_buckets<K: Ord, T>(mut buckets: Vec<(K, Vec<T>)>) -> Vec<T> {
    buckets.sort_by(|a, b| a.0.cmp(&b.0));
    let mut out = Vec::with_capacity(buckets.iter().map(|(_, v)| v.len()).sum());
    buckets
        .into_iter()
        .for_each(|(_, mut b)| out.append(&mut b));
    out
}
fn u32_le(b: &[u8]) -> u32 {
    u32::from_le_bytes(b[..4].try_into().unwrap())
}
fn u64_le(b: &[u8]) -> u64 {
    u64::from_le_bytes(b[..8].try_into().unwrap())
}
#[cfg(test)]
mod tests {
    use super::super::ngram::{build_query512_any, build_sig512};
    use super::*;
    fn mk_loc(doc_id: u64, offset: u64, text: &[u8]) -> (DocMeta, JsonSig512) {
        (
            DocMeta {
                doc_id,
                pack_id: 0,
                flags_and_pad: 0,
                offset,
                length: text.len() as u64,
            },
            build_sig512(text),
        )
    }
    #[test]
    fn crc32_slice_by_8_matches_ieee_vector_and_reference() {
        assert_eq!(
            (crc32_ieee(b""), crc32_ieee(b"123456789")),
            (0, 0xCBF4_3926)
        );
        let mut buf = Vec::with_capacity(512);
        for len in 0..=512usize {
            buf.clear();
            buf.extend((0..len).map(|i| (i.wrapping_mul(37) ^ 0xA5) as u8));
            let want = !buf.iter().fold(0xFFFF_FFFFu32, |c, &b| {
                CRC32_TABLES[0][((c ^ u32::from(b)) & 0xFF) as usize] ^ (c >> 8)
            });
            assert_eq!(crc32_ieee(&buf), want, "len={len}");
        }
    }
    #[test]
    fn prune_by_ngram_any_keeps_union_and_empty_queries_stand_down() {
        let pairs: Vec<_> = [
            r#"{"id":0,"status":"ok"}"#,
            r#"{"id":1,"status":"error"}"#,
            r#"{"id":2,"incident":"sev1"}"#,
            r#"{"id":3,"status":"warn"}"#,
        ]
        .iter()
        .enumerate()
        .map(|(i, t)| mk_loc(i as u64, 0, t.as_bytes()))
        .collect();
        let ngrams: Vec<JsonSig512> = pairs.iter().map(|p| p.1).collect();
        let queries = build_query512_any(&[r#""status":"error""#, r#""incident":"sev1""#]).unwrap();
        assert_eq!(
            prune_by_ngram_any_soa(std::vec![0, 1, 2, 3], &ngrams, &queries),
            (std::vec![1, 2], 2)
        );
        assert_eq!(
            prune_by_ngram_any_soa(std::vec![0, 1, 2, 3], &ngrams, &[]),
            (std::vec![0, 1, 2, 3], 0)
        );
    }
    #[test]
    fn manifest_decode_rejects_corrupt_counts_and_cut_units_handles_unsorted() {
        for packs in [u32::MAX, 0u32] {
            let mut bad = Vec::from(*MANIFEST_MAGIC);
            [MANIFEST_VERSION, packs]
                .iter()
                .for_each(|w| bad.extend_from_slice(&w.to_le_bytes()));
            bad.extend_from_slice(&u64::MAX.to_le_bytes());
            assert!(Manifest::decode(&bad).is_err());
        }
        let meta = [
            mk_loc(0, 100, b"0123456789").0,
            mk_loc(1, 10, b"0123456789").0,
        ];
        assert_eq!(cut_units(&[0, 1], &[0, 2], &meta).len(), 2);
    }
}
