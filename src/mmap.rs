// SPDX-License-Identifier: AGPL-3.0-only

//! Zero-dependency OS memory mapping, bounded file descriptor pooling, and coalesced extent reads.

use std::collections::HashMap;
use std::fs::File;
use std::io;
#[cfg(any(unix, windows))]
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// Memory-access hint passed to OS virtual-memory mapping (`madvise` on Unix).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MmapAdvice {
    /// Sequential forward scan (`MADV_SEQUENTIAL`).
    Sequential,
    /// Random extent / index access (`MADV_RANDOM`).
    Random,
}

#[cfg(unix)]
mod unix_ffi {
    use std::ffi::c_void;

    pub const PROT_READ: i32 = 1;
    pub const MAP_PRIVATE: i32 = 2;
    pub const MAP_FAILED: *mut c_void = !0usize as *mut c_void;
    pub const MADV_RANDOM: i32 = 1;
    pub const MADV_SEQUENTIAL: i32 = 2;

    #[link(name = "c")]
    unsafe extern "C" {
        #[cfg_attr(
            all(target_os = "linux", target_env = "gnu", target_pointer_width = "32"),
            link_name = "mmap64"
        )]
        pub fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut c_void;
        pub fn munmap(addr: *mut c_void, len: usize) -> i32;
        pub fn madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;
    }
}

#[cfg(windows)]
mod win_ffi {
    use std::ffi::c_void;

    pub type Handle = *mut c_void;
    pub const PAGE_READONLY: u32 = 0x02;
    pub const FILE_MAP_READ: u32 = 0x0004;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        pub fn CreateFileMappingW(
            hFile: Handle,
            lpFileMappingAttributes: *const c_void,
            flProtect: u32,
            dwMaximumSizeHigh: u32,
            dwMaximumSizeLow: u32,
            lpName: *const u16,
        ) -> Handle;
        pub fn MapViewOfFile(
            hFileMappingObject: Handle,
            dwDesiredAccess: u32,
            dwFileOffsetHigh: u32,
            dwFileOffsetLow: u32,
            dwNumberOfBytesToMap: usize,
        ) -> *mut c_void;
        pub fn UnmapViewOfFile(lpBaseAddress: *const c_void) -> i32;
        pub fn CloseHandle(hObject: Handle) -> i32;
    }
}

/// Read-only memory-mapped file region backed directly by POSIX `mmap` or Win32 `CreateFileMappingW`/`MapViewOfFile`.
#[cfg(any(unix, windows))]
#[derive(Debug)]
pub struct MmapBuf {
    ptr: std::ptr::NonNull<u8>,
    len: usize,
}

#[cfg(any(unix, windows))]
// SAFETY: `MmapBuf` exposes immutable shared access (`&[u8]`) to a read-only file mapping whose
// lifetime is tied to `self`; read-only views can be safely shared across threads.
unsafe impl Send for MmapBuf {}
#[cfg(any(unix, windows))]
// SAFETY: `MmapBuf` never mutates mapped memory.
unsafe impl Sync for MmapBuf {}

#[cfg(any(unix, windows))]
impl MmapBuf {
    /// Map the entire contents of `file` read-only (`PROT_READ | MAP_PRIVATE` on Unix,
    /// `PAGE_READONLY` / `FILE_MAP_READ` on Windows).
    ///
    /// # Safety
    /// The caller must guarantee the underlying file is not truncated, shrunk, or modified
    /// externally while this `MmapBuf` (or any slice borrowed from it) remains alive; external
    /// truncation on a mapped file raises `SIGBUS` on POSIX or in-page errors on Windows.
    pub unsafe fn map(file: &File, advice: MmapAdvice) -> io::Result<Self> {
        let raw_len = file.metadata()?.len();
        if raw_len > isize::MAX as u64 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "file length exceeds isize::MAX for slice mapping",
            ));
        }
        let len = raw_len as usize;
        if len == 0 {
            return Ok(Self {
                ptr: std::ptr::NonNull::dangling(),
                len: 0,
            });
        }

        #[cfg(unix)]
        {
            use std::os::fd::AsRawFd;
            // SAFETY: `file.as_raw_fd()` is a valid open descriptor and `len > 0 && len <= isize::MAX`.
            let mapped = unsafe {
                unix_ffi::mmap(
                    std::ptr::null_mut(),
                    len,
                    unix_ffi::PROT_READ,
                    unix_ffi::MAP_PRIVATE,
                    file.as_raw_fd(),
                    0,
                )
            };
            if mapped == unix_ffi::MAP_FAILED {
                return Err(io::Error::last_os_error());
            }
            let adv = match advice {
                MmapAdvice::Sequential => unix_ffi::MADV_SEQUENTIAL,
                MmapAdvice::Random => unix_ffi::MADV_RANDOM,
            };
            // SAFETY: `[mapped .. mapped + len)` was just returned by `mmap`. Best-effort kernel hint.
            let _ = unsafe { unix_ffi::madvise(mapped, len, adv) };
            let ptr = std::ptr::NonNull::new(mapped.cast::<u8>())
                .ok_or_else(|| io::Error::other("mmap returned null pointer"))?;
            Ok(Self { ptr, len })
        }

        #[cfg(windows)]
        {
            use std::os::windows::io::AsRawHandle;
            let _ = advice;
            // SAFETY: `file.as_raw_handle()` is a valid open Win32 file handle and `len > 0`.
            let mapping = unsafe {
                win_ffi::CreateFileMappingW(
                    file.as_raw_handle().cast(),
                    std::ptr::null(),
                    win_ffi::PAGE_READONLY,
                    0,
                    0,
                    std::ptr::null(),
                )
            };
            if mapping.is_null() {
                return Err(io::Error::last_os_error());
            }
            // SAFETY: `mapping` is a valid section handle; Win32 keeps the section alive while
            // the mapped view exists even after `CloseHandle(mapping)`.
            let view =
                unsafe { win_ffi::MapViewOfFile(mapping, win_ffi::FILE_MAP_READ, 0, 0, len) };
            let err = if view.is_null() {
                Some(io::Error::last_os_error())
            } else {
                None
            };
            unsafe {
                win_ffi::CloseHandle(mapping);
            }
            if let Some(e) = err {
                return Err(e);
            }
            let ptr = std::ptr::NonNull::new(view.cast::<u8>())
                .ok_or_else(|| io::Error::other("MapViewOfFile returned null pointer"))?;
            Ok(Self { ptr, len })
        }
    }

    /// Open `path` read-only and map its contents via [`Self::map`].
    ///
    /// # Safety
    /// Same immutability contract as [`Self::map`].
    pub unsafe fn open(path: &Path, advice: MmapAdvice) -> io::Result<Self> {
        let file = File::open(path)?;
        // SAFETY: caller upheld `Self::open` preconditions for the returned `MmapBuf`.
        unsafe { Self::map(&file, advice) }
    }
}

#[cfg(any(unix, windows))]
impl Deref for MmapBuf {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &[u8] {
        // SAFETY: if `len == 0`, `ptr` is non-null aligned `dangling()` and slice is empty;
        // otherwise `[ptr .. ptr + len)` is a valid read-only OS file mapping.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}

#[cfg(any(unix, windows))]
impl Drop for MmapBuf {
    fn drop(&mut self) {
        if self.len > 0 {
            #[cfg(unix)]
            {
                // SAFETY: `[self.ptr .. self.ptr + self.len)` came from `unix_ffi::mmap`.
                let _ = unsafe { unix_ffi::munmap(self.ptr.as_ptr().cast(), self.len) };
            }
            #[cfg(windows)]
            {
                // SAFETY: `self.ptr` came from `win_ffi::MapViewOfFile`.
                let _ = unsafe { win_ffi::UnmapViewOfFile(self.ptr.as_ptr().cast()) };
            }
        }
    }
}

const LRU_NIL: u32 = u32::MAX;

#[derive(Debug)]
struct LruNode {
    path: PathBuf,
    file: Arc<File>,
    prev: u32,
    next: u32,
}

#[derive(Debug, Default)]
struct BoundedFilePoolInner {
    max_open_files: usize,
    nodes: Vec<LruNode>,
    free: Vec<u32>,
    head: u32,
    tail: u32,
    entries: HashMap<PathBuf, u32>,
}

impl BoundedFilePoolInner {
    #[inline]
    fn detach(&mut self, idx: u32) {
        let (p, n) = {
            let node = &self.nodes[idx as usize];
            (node.prev, node.next)
        };
        if p != LRU_NIL {
            self.nodes[p as usize].next = n;
        } else {
            self.head = n;
        }
        if n != LRU_NIL {
            self.nodes[n as usize].prev = p;
        } else {
            self.tail = p;
        }
        self.nodes[idx as usize].prev = LRU_NIL;
        self.nodes[idx as usize].next = LRU_NIL;
    }

    #[inline]
    fn push_tail(&mut self, idx: u32) {
        let old_tail = self.tail;
        self.nodes[idx as usize].prev = old_tail;
        self.nodes[idx as usize].next = LRU_NIL;
        if old_tail != LRU_NIL {
            self.nodes[old_tail as usize].next = idx;
        } else {
            self.head = idx;
        }
        self.tail = idx;
    }

    #[inline]
    fn touch(&mut self, idx: u32) {
        if self.tail != idx {
            self.detach(idx);
            self.push_tail(idx);
        }
    }
}

/// Thread-safe $O(1)$ intrusive-LRU cache of read-only file descriptors bounded to `max_open_files`.
#[derive(Debug)]
#[allow(dead_code)]
pub(crate) struct BoundedFilePool {
    inner: Mutex<BoundedFilePoolInner>,
}

#[allow(dead_code)]
impl BoundedFilePool {
    pub(crate) fn new(max_open_files: usize) -> Self {
        Self {
            inner: Mutex::new(BoundedFilePoolInner {
                max_open_files: max_open_files.max(1),
                nodes: Vec::new(),
                free: Vec::new(),
                head: LRU_NIL,
                tail: LRU_NIL,
                entries: HashMap::new(),
            }),
        }
    }

    pub(crate) fn get_or_open(&self, path: &Path) -> io::Result<Arc<File>> {
        {
            let mut guard = self
                .inner
                .lock()
                .map_err(|_| io::Error::other("bounded file pool poisoned"))?;
            if let Some(&idx) = guard.entries.get(path) {
                let f = Arc::clone(&guard.nodes[idx as usize].file);
                guard.touch(idx);
                return Ok(f);
            }
        }

        let opened = Arc::new(File::open(path)?);
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| io::Error::other("bounded file pool poisoned"))?;
        if let Some(&idx) = guard.entries.get(path) {
            let f = Arc::clone(&guard.nodes[idx as usize].file);
            guard.touch(idx);
            return Ok(f);
        }
        while guard.entries.len() >= guard.max_open_files {
            let evict = guard.head;
            if evict == LRU_NIL {
                break;
            }
            guard.detach(evict);
            let old_path = core::mem::take(&mut guard.nodes[evict as usize].path);
            guard.entries.remove(&old_path);
            guard.free.push(evict);
        }
        let key = path.to_path_buf();
        let node = LruNode {
            path: key.clone(),
            file: Arc::clone(&opened),
            prev: LRU_NIL,
            next: LRU_NIL,
        };
        let idx = if let Some(slot) = guard.free.pop() {
            guard.nodes[slot as usize] = node;
            slot
        } else {
            let slot = guard.nodes.len() as u32;
            guard.nodes.push(node);
            slot
        };
        guard.push_tail(idx);
        guard.entries.insert(key, idx);
        Ok(opened)
    }
}

impl Default for BoundedFilePool {
    fn default() -> Self {
        Self::new(128)
    }
}

/// Read sorted `(offset, len)` byte extents from `file`, coalescing nearby extents separated by
/// at most `merge_gap` bytes into contiguous reads bounded by `max_chunk` (`>= range.len()`).
#[allow(dead_code)]
pub(crate) fn read_extents_coalesced<F>(
    file: &File,
    sorted_ranges: &[(u64, usize)],
    merge_gap: u64,
    max_chunk: usize,
    scratch: &mut Vec<u8>,
    mut on_range: F,
) -> io::Result<()>
where
    F: FnMut(usize, &[u8]) -> io::Result<()>,
{
    #[cfg(target_family = "wasm")]
    {
        let _ = (
            file,
            sorted_ranges,
            merge_gap,
            max_chunk,
            scratch,
            &mut on_range,
        );
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "file extent I/O unsupported on wasm",
        ))
    }

    #[cfg(not(target_family = "wasm"))]
    {
        if sorted_ranges.is_empty() {
            return Ok(());
        }
        let max_chunk = max_chunk.max(64 * 1024);
        let mut i = 0usize;
        while i < sorted_ranges.len() {
            let base_off = sorted_ranges[i].0;
            let mut batch_end = base_off.saturating_add(sorted_ranges[i].1 as u64);
            let mut j = i + 1;
            while j < sorted_ranges.len() {
                let (next_off, next_len) = sorted_ranges[j];
                let next_end = next_off.saturating_add(next_len as u64);
                let gap = next_off.saturating_sub(batch_end);
                let merged_len = next_end.saturating_sub(base_off);
                if gap <= merge_gap && merged_len <= max_chunk as u64 {
                    batch_end = batch_end.max(next_end);
                    j += 1;
                } else {
                    break;
                }
            }

            let total_len = usize::try_from(batch_end - base_off)
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "extent overflow"))?;
            scratch.resize(total_len, 0);
            read_exact_at(file, base_off, &mut scratch[..total_len])?;

            for (idx, &(off, len)) in sorted_ranges[i..j].iter().enumerate() {
                let rel = (off - base_off) as usize;
                on_range(i + idx, &scratch[rel..rel + len])?;
            }
            i = j;
        }
        Ok(())
    }
}

#[cfg(all(not(target_family = "wasm"), unix))]
#[allow(dead_code)]
pub(crate) fn read_exact_at(file: &File, offset: u64, buf: &mut [u8]) -> io::Result<()> {
    use std::os::unix::fs::FileExt;
    file.read_exact_at(buf, offset)
}

#[cfg(all(not(target_family = "wasm"), windows))]
#[allow(dead_code)]
pub(crate) fn read_exact_at(file: &File, mut offset: u64, mut buf: &mut [u8]) -> io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        let n = file.seek_read(buf, offset)?;
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "failed to fill whole buffer via seek_read",
            ));
        }
        offset += n as u64;
        buf = &mut buf[n..];
    }
    Ok(())
}

#[cfg(any(target_family = "wasm", all(not(unix), not(windows))))]
#[allow(dead_code)]
pub(crate) fn read_exact_at(_file: &File, _offset: u64, _buf: &mut [u8]) -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "positional file read unsupported on this platform",
    ))
}
