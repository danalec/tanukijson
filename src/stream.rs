// SPDX-License-Identifier: Apache-2.0

//! Streaming and NDJSON layer: [`StreamTapeParser`], [`LazyNdJsonIter`], [`ReaderStream`], [`parallel_stream_file`], plus `dom`-gated `StreamParser`/`NdJsonIter` and `venturi`-gated `ColumnBatchStreamIter` (`std`).
use super::byte_scan::{find_document_end, find_document_end_finish, memchr_newline};
use super::index_parser::ParserScratch;
#[cfg(feature = "dom")]
use super::index_parser::parse_with_scratch;
use super::ondemand::LazyOndemand;
use super::parser::JsonParseError;
use super::tape::{Tape, parse_tape_bytes_into};
#[cfg(feature = "dom")]
use super::value::Arena;
use core::str;
#[cfg(any(feature = "dom", feature = "venturi"))]
use std::string::String;
use std::{io, path::Path, vec::Vec};
#[derive(Default)]
struct ByteStreamCore {
    buf: Vec<u8>,
    pos: usize,
    scratch: ParserScratch,
}
impl ByteStreamCore {
    fn next_span(&mut self) -> Option<(usize, usize)> {
        if self.pos >= 64 * 1024
            && (self.pos >= self.buf.len() / 2 || self.buf.len() - self.pos < 4096)
        {
            let rem = self.buf.len() - self.pos;
            self.buf.copy_within(self.pos.., 0);
            self.buf.truncate(rem);
            self.pos = 0;
        }
        loop {
            let end = find_document_end(&self.buf[self.pos..])?;
            if end == 0 {
                self.pos += 1;
                continue;
            }
            let start = self.pos;
            self.pos += end;
            return Some((start, start + end));
        }
    }
    fn finish_span(&mut self) -> Option<(usize, usize)> {
        while self.pos < self.buf.len()
            && matches!(self.buf[self.pos], b' ' | b'\t' | b'\n' | b'\r')
        {
            self.pos += 1;
        }
        if self.pos >= self.buf.len() {
            self.buf.clear();
            self.pos = 0;
            return None;
        }
        let end =
            find_document_end_finish(&self.buf[self.pos..]).unwrap_or(self.buf.len() - self.pos);
        let start = self.pos;
        self.pos += end;
        Some((start, start + end))
    }
}
/// Incremental carry-over stream parser yielding one [`Arena`] per complete top-level JSON document.
#[cfg(feature = "dom")]
#[derive(Default)]
pub struct StreamParser {
    core: ByteStreamCore,
}
#[cfg(feature = "dom")]
impl StreamParser {
    crate::impl_methods!(
        pub fn new() -> Self => Self::default();
        pub fn feed(&mut self, bytes: &[u8]) => self.core.buf.extend_from_slice(bytes);
        pub fn into_inner(self) -> Vec<u8> => self.core.buf;
    );
    fn parse_slice(&mut self, start: usize, end: usize) -> Result<Arena, JsonParseError> {
        let res = match str::from_utf8(&self.core.buf[start..end]) {
            Ok(s) => parse_with_scratch(s, &mut self.core.scratch),
            Err(_) => Err(JsonParseError {
                message: String::from("Invalid UTF-8 in stream input"),
                line: 1,
                col: 1,
            }),
        };
        if self.core.pos >= self.core.buf.len() {
            self.core.buf.clear();
            self.core.pos = 0;
        }
        res
    }
    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self) -> Result<Option<Arena>, JsonParseError> {
        let Some((s, e)) = self.core.next_span() else {
            return Ok(None);
        };
        self.parse_slice(s, e).map(Some)
    }
    /// Flush any trailing bytes at end-of-stream (e.g. a bare number without delimiter).
    pub fn finish(&mut self) -> Option<Result<Arena, JsonParseError>> {
        let (s, e) = self.core.finish_span()?;
        Some(self.parse_slice(s, e))
    }
}
#[cfg(feature = "dom")]
impl core::fmt::Debug for StreamParser {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("StreamParser")
            .field("buf_len", &self.core.buf.len())
            .field("pos", &self.core.pos)
            .finish()
    }
}
/// Incremental carry-over stream parser yielding one zero-copy [`Tape`] per complete JSON document.
#[derive(Default)]
pub struct StreamTapeParser {
    core: ByteStreamCore,
}
impl StreamTapeParser {
    crate::impl_methods!(
        pub fn new() -> Self => Self::default();
        pub fn feed(&mut self, bytes: &[u8]) => self.core.buf.extend_from_slice(bytes);
        pub fn into_inner(self) -> Vec<u8> => self.core.buf;
    );
    fn parse_slice(&mut self, start: usize, end: usize) -> Result<Tape<'_>, JsonParseError> {
        let mut tape = Tape::new();
        parse_tape_bytes_into(
            &self.core.buf[start..end],
            &mut self.core.scratch,
            &mut tape,
        )?;
        Ok(tape)
    }
    pub fn next_tape(&mut self) -> Result<Option<Tape<'_>>, JsonParseError> {
        let Some((s, e)) = self.core.next_span() else {
            return Ok(None);
        };
        self.parse_slice(s, e).map(Some)
    }
    pub fn finish(&mut self) -> Option<Result<Tape<'_>, JsonParseError>> {
        let (s, e) = self.core.finish_span()?;
        Some(self.parse_slice(s, e))
    }
}
/// Lazy NDJSON line iterator yielding one [`LazyOndemand`] cursor per non-empty line.
pub struct LazyNdJsonIter<'a> {
    input: &'a str,
    pos: usize,
    scratch: ParserScratch,
}
impl<'a> LazyNdJsonIter<'a> {
    pub fn new(input: &'a str) -> Self {
        Self {
            input,
            pos: 0,
            scratch: ParserScratch::new(),
        }
    }
    pub fn next_doc(&mut self) -> Option<Result<LazyOndemand<'a>, JsonParseError>> {
        let bytes = self.input.as_bytes();
        loop {
            while self.pos < bytes.len() && matches!(bytes[self.pos], b' ' | b'\t' | b'\r') {
                self.pos += 1;
            }
            if self.pos >= bytes.len() {
                return None;
            }
            let rest = &self.input[self.pos..];
            let line_end = memchr_newline(rest.as_bytes()).unwrap_or(rest.len());
            let line = rest[..line_end]
                .strip_suffix('\r')
                .unwrap_or(&rest[..line_end]);
            self.pos += line_end + usize::from(line_end < rest.len());
            if !line.is_empty() {
                return Some(LazyOndemand::from_scratch(line, &mut self.scratch));
            }
        }
    }
}
/// Pull-based Venturi columnar batch iterator over NDJSON byte slices.
#[cfg(feature = "venturi")]
pub struct ColumnBatchStreamIter<'a> {
    input: &'a [u8],
    pos: usize,
    plan: &'a crate::venturi::ProjectionPlan,
    cfg: crate::venturi::ProjectorConfig,
    scratch: ParserScratch,
    batch: crate::venturi::ColumnBatch,
}
#[cfg(feature = "venturi")]
impl<'a> ColumnBatchStreamIter<'a> {
    pub fn new(
        input: &'a [u8],
        plan: &'a crate::venturi::ProjectionPlan,
        cfg: crate::venturi::ProjectorConfig,
    ) -> Self {
        Self {
            input,
            pos: 0,
            plan,
            cfg,
            scratch: ParserScratch::new(),
            batch: crate::venturi::ColumnBatch::with_capacity(
                plan,
                cfg.effective_batch_rows().max(1),
            ),
        }
    }
    pub fn next_batch(&mut self) -> Option<Result<&crate::venturi::ColumnBatch, JsonParseError>> {
        let target_rows = self.cfg.effective_batch_rows().max(1);
        loop {
            while self.pos < self.input.len() && self.input[self.pos].is_ascii_whitespace() {
                self.pos += 1;
            }
            if self.pos >= self.input.len() {
                return None;
            }
            let start = self.pos;
            let mut lines = 0usize;
            let mut scan = start;
            while scan < self.input.len() && lines < target_rows {
                if let Some(nl) = memchr_newline(&self.input[scan..]) {
                    scan += nl + 1;
                    lines += 1;
                } else {
                    scan = self.input.len();
                    break;
                }
            }
            self.pos = scan;
            let s = match str::from_utf8(&self.input[start..scan]) {
                Ok(v) => v,
                Err(_) => {
                    return Some(Err(JsonParseError {
                        message: String::from("Invalid UTF-8 in stream input"),
                        line: 1,
                        col: 1,
                    }));
                }
            };
            match crate::venturi::projector::project_ndjson_single_batch(
                s,
                self.plan,
                self.cfg,
                &mut self.scratch,
                &mut self.batch,
            ) {
                Ok(()) if !self.batch.is_empty() => return Some(Ok(&self.batch)),
                Ok(()) => continue,
                Err(e) => return Some(Err(e)),
            }
        }
    }
}
/// Double-buffered background chunk reader over any `std::io::Read`.
pub struct ReaderStream<R: io::Read + Send + 'static> {
    #[cfg(not(target_family = "wasm"))]
    rx: std::sync::mpsc::Receiver<io::Result<Vec<u8>>>,
    #[cfg(not(target_family = "wasm"))]
    _phantom: core::marker::PhantomData<R>,
    #[cfg(target_family = "wasm")]
    reader: R,
    #[cfg(target_family = "wasm")]
    buf_cap: usize,
    done: bool,
}
/// Create a double-buffered [`ReaderStream`] from `reader` with chunk capacity `buf_cap`.
pub fn from_reader<R: io::Read + Send + 'static>(reader: R, buf_cap: usize) -> ReaderStream<R> {
    let cap = buf_cap.max(4096);
    #[cfg(not(target_family = "wasm"))]
    {
        let (tx, rx) = std::sync::mpsc::sync_channel(2);
        std::thread::spawn(move || {
            let mut r = reader;
            loop {
                let mut buf = Vec::with_capacity(cap);
                let mut total = 0usize;
                let res = loop {
                    if total == buf.capacity() {
                        break Ok(());
                    }
                    buf.resize(buf.capacity(), 0);
                    match r.read(&mut buf[total..]) {
                        Ok(0) => break Ok(()),
                        Ok(n) => {
                            total += n;
                            if total >= cap {
                                break Ok(());
                            }
                        }
                        Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                        Err(e) => break Err(e),
                    }
                };
                match res {
                    Ok(()) if total == 0 => break,
                    Ok(()) => {
                        buf.truncate(total);
                        if tx.send(Ok(buf)).is_err() {
                            break;
                        }
                    }
                    Err(e) => {
                        let _ = tx.send(Err(e));
                        break;
                    }
                }
            }
        });
        ReaderStream {
            rx,
            _phantom: core::marker::PhantomData,
            done: false,
        }
    }
    #[cfg(target_family = "wasm")]
    ReaderStream {
        reader,
        buf_cap: cap,
        done: false,
    }
}
impl<R: io::Read + Send + 'static> Iterator for ReaderStream<R> {
    type Item = io::Result<Vec<u8>>;
    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        #[cfg(not(target_family = "wasm"))]
        match self.rx.recv() {
            Ok(item) => {
                if item.is_err() {
                    self.done = true;
                }
                Some(item)
            }
            Err(_) => {
                self.done = true;
                None
            }
        }
        #[cfg(target_family = "wasm")]
        {
            let mut buf = std::vec![0u8; self.buf_cap];
            match self.reader.read(&mut buf) {
                Ok(0) => {
                    self.done = true;
                    None
                }
                Ok(n) => {
                    buf.truncate(n);
                    Some(Ok(buf))
                }
                Err(e) => {
                    self.done = true;
                    Some(Err(e))
                }
            }
        }
    }
}
fn parallel_stream_bytes<T, F>(bytes: &[u8], f: F) -> io::Result<Vec<T>>
where
    T: Send,
    F: Fn(usize, &[u8]) -> Result<T, JsonParseError> + Sync,
{
    if bytes.is_empty() {
        return Ok(Vec::new());
    }
    let threads = crate::pool::effective_threads().max(1);
    let step = (bytes.len() / (threads * 2).max(2)).max(65_536);
    let mut ranges = Vec::new();
    let mut off = 0usize;
    while off < bytes.len() {
        let approx = (off + step).min(bytes.len());
        let end = if approx < bytes.len() {
            memchr_newline(&bytes[approx..]).map_or(bytes.len(), |nl| approx + nl + 1)
        } else {
            bytes.len()
        };
        ranges.push((off, end));
        off = end;
    }
    let results =
        crate::pool::global_pool().par_map_indexed(ranges.len(), 2, &|cidx, _: &mut ()| {
            let (s, e) = ranges[cidx];
            f(cidx, &bytes[s..e])
        });
    let mut out = Vec::with_capacity(results.len());
    for r in results {
        out.push(r.map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?);
    }
    Ok(out)
}
/// Read `path` and run `f(chunk_idx, chunk_bytes)` in parallel across newline-aligned chunks.
pub fn parallel_stream_file<T, F>(path: &Path, f: F) -> io::Result<Vec<T>>
where
    T: Send,
    F: Fn(usize, &[u8]) -> Result<T, JsonParseError> + Sync,
{
    let data = std::fs::read(path)?;
    parallel_stream_bytes(&data, f)
}
/// Memory-map `path` (on Unix) and run `f(chunk_idx, chunk_bytes)` in parallel across newline-aligned chunks.
///
/// # Safety
/// Caller must ensure `path` is not truncated or concurrently modified while mapped.
pub unsafe fn parallel_stream_file_mmap<T, F>(path: &Path, f: F) -> io::Result<Vec<T>>
where
    T: Send,
    F: Fn(usize, &[u8]) -> Result<T, JsonParseError> + Sync,
{
    #[cfg(unix)]
    {
        let mapped =
            unsafe { crate::mmap::MmapBuf::open(path, crate::mmap::MmapAdvice::Sequential)? };
        parallel_stream_bytes(&mapped, f)
    }
    #[cfg(not(unix))]
    {
        parallel_stream_file(path, f)
    }
}
/// Iterator over NDJSON (newline-delimited JSON) input.
#[cfg(feature = "dom")]
pub struct NdJsonIter<'a> {
    input: &'a str,
    pos: usize,
    scratch: ParserScratch,
}
#[cfg(feature = "dom")]
impl<'a> Iterator for NdJsonIter<'a> {
    type Item = Result<Arena, JsonParseError>;
    fn next(&mut self) -> Option<Self::Item> {
        loop {
            while self.pos < self.input.len()
                && matches!(self.input.as_bytes()[self.pos], b' ' | b'\t' | b'\r')
            {
                self.pos += 1;
            }
            if self.pos >= self.input.len() {
                return None;
            }
            let rest = &self.input[self.pos..];
            let line_end = crate::byte_scan::memchr_newline(rest.as_bytes()).unwrap_or(rest.len());
            let line = rest[..line_end]
                .strip_suffix('\r')
                .unwrap_or(&rest[..line_end]);
            self.pos += line_end + usize::from(line_end < rest.len());
            if !line.is_empty() {
                return Some(parse_with_scratch(line, &mut self.scratch));
            }
        }
    }
}
/// Split `&str` on newlines and lazily yield each non-empty line as an [`Arena`].
#[cfg(feature = "dom")]
pub fn ndjson(input: &str) -> NdJsonIter<'_> {
    NdJsonIter {
        input,
        pos: 0,
        scratch: ParserScratch::new(),
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "dom")]
    use crate::Value;
    #[cfg(feature = "dom")]
    fn nd_ok(s: &str) -> Vec<Arena> {
        ndjson(s).collect::<Result<_, _>>().unwrap()
    }
    #[cfg(feature = "dom")]
    fn gi(a: &Arena, k: &str) -> Option<i64> {
        a.root().get(a, k).and_then(|v| v.as_i64())
    }
    #[cfg(feature = "dom")]
    #[test]
    fn ndjson_lines_crlf_escapes_errors_and_blank_skip() {
        let a = nd_ok("{\"a\":1}\n{\"b\":2}\n{\"c\":3}\n");
        assert_eq!(
            (a.len(), gi(&a[0], "a"), gi(&a[1], "b"), gi(&a[2], "c")),
            (3, Some(1), Some(2), Some(3))
        );
        assert_eq!(nd_ok("\n\n   \n{\"a\":1}\n\n\n{\"b\":2}\n\n").len(), 2);
        let res: Vec<_> = ndjson("{\"a\":1}\n{bad}\n{\"c\":3}\n").collect();
        assert!(res.len() == 3 && res[0].is_ok() && res[1].is_err() && res[2].is_ok());
        let crlf = nd_ok("{\"a\":1}\r\n{\"b\":2}\r\n");
        assert_eq!((crlf.len(), gi(&crlf[1], "b")), (2, Some(2)));
        let esc = nd_ok("[\"line1\\nline2\"]\n[1,2,3]\n");
        assert_eq!(
            (
                esc.len(),
                esc[0].root().as_array(&esc[0]).unwrap()[0].as_str(&esc[0])
            ),
            (2, Some("line1\nline2"))
        );
        let mut many = "\n".repeat(50_000);
        many.push_str(r#"{"ok":true}"#);
        assert_eq!(nd_ok(&many).len(), 1);
    }
    #[cfg(feature = "dom")]
    #[test]
    fn stream_parser_chunks_documents_and_finish() {
        let mut p = StreamParser::new();
        p.feed(b"{\"a\":");
        assert!(p.next().unwrap().is_none());
        p.feed(b"1}");
        let a = p.next().unwrap().unwrap();
        assert!(gi(&a, "a") == Some(1) && p.next().unwrap().is_none());
        let mut pm = StreamParser::new();
        pm.feed(b"[1,2,3] [4,5,6] [7,8,9]");
        for _ in 0..3 {
            let x = pm.next().unwrap().unwrap();
            assert_eq!(x.root().len(&x), 3);
        }
        assert!(pm.next().unwrap().is_none());
        type Case<'a> = (&'a [&'a [u8]], &'a str, Option<&'a str>);
        const CASES: &[Case<'_>] = &[
            (&[b"   \n\t  {\"a\":1}"], "a", None),
            (&[br#"{"a":"}"}"#], "a", Some("}")),
            (
                &[br#"{"a": "hello"#, br#" world"}"#],
                "a",
                Some("hello world"),
            ),
            (&[br#"{"a":"he said \"hi\""}"#], "a", Some("he said \"hi\"")),
        ];
        for &(chunks, key, want) in CASES {
            let mut sp = StreamParser::new();
            for c in chunks {
                sp.feed(c);
            }
            let doc = sp.next().unwrap().unwrap();
            let v = doc.root().get(&doc, key);
            if let Some(w) = want {
                assert_eq!(v.and_then(|x| x.as_str(&doc)), Some(w));
            } else {
                assert_eq!(gi(&doc, key), Some(1));
            }
            assert!(sp.next().unwrap().is_none());
        }
        let mut sc = StreamParser::new();
        sc.feed(b"true 42 null \"x\"");
        assert_eq!(sc.next().unwrap().unwrap().root(), Value::Bool(true));
        assert_eq!(sc.next().unwrap().unwrap().root().as_i64(), Some(42));
        assert_eq!(sc.next().unwrap().unwrap().root(), Value::Null);
        let a4 = sc.next().unwrap().unwrap();
        assert!(a4.root().as_str(&a4) == Some("x") && sc.next().unwrap().is_none());
        let (mut ws, mut sp3, mut inv, mut ii, mut num) = (
            StreamParser::new(),
            StreamParser::new(),
            StreamParser::new(),
            StreamParser::new(),
            StreamParser::new(),
        );
        for chunk in [b"   \n\t  ".as_slice(), b"   \n"] {
            ws.feed(chunk);
            assert!(ws.next().unwrap().is_none());
        }
        for c in [b"[1,".as_slice(), b"2,", b"3]"] {
            sp3.feed(c);
        }
        let d3 = sp3.next().unwrap().unwrap();
        assert_eq!(d3.root().as_array(&d3).unwrap().len(), 3);
        inv.feed(b"x {\"a\":1}");
        assert!(inv.next().unwrap().is_none());
        ii.feed(b"{\"a\":1} leftover");
        let _ = ii.next().unwrap();
        assert_eq!(&ii.into_inner(), b"{\"a\":1} leftover");
        for c in [b"123".as_slice(), b"45"] {
            num.feed(c);
            assert!(num.next().unwrap().is_none());
        }
        assert!(
            num.finish().unwrap().unwrap().root().as_i64() == Some(12345) && num.finish().is_none()
        );
    }
    #[test]
    fn stream_tape_lazy_reader_and_parallel_file() {
        let mut st = StreamTapeParser::new();
        st.feed(br#"{"k":1} [10,20"#);
        let t1 = st.next_tape().unwrap().unwrap();
        assert_eq!(t1.root().get("k").and_then(|v| v.as_i64()), Some(1));
        assert!(st.next_tape().unwrap().is_none());
        st.feed(b"] 99");
        let t2 = st.next_tape().unwrap().unwrap();
        assert_eq!(t2.root().len(), 2);
        let t3 = st.finish().unwrap().unwrap();
        assert_eq!(t3.root().as_i64(), Some(99));
        let mut lz = LazyNdJsonIter::new("{\"x\":1}\n\n{\"x\":2}\n");
        let v1 = lz
            .next_doc()
            .unwrap()
            .unwrap()
            .root()
            .unwrap()
            .find_field_with("x", |v| v.as_i64())
            .unwrap()
            .unwrap()
            .unwrap();
        let v2 = lz
            .next_doc()
            .unwrap()
            .unwrap()
            .root()
            .unwrap()
            .find_field_with("x", |v| v.as_i64())
            .unwrap()
            .unwrap()
            .unwrap();
        assert!(lz.next_doc().is_none());
        assert_eq!((v1, v2), (1, 2));
        let reader = std::io::Cursor::new(b"{\"a\":1}\n{\"a\":2}\n".to_vec());
        let chunks: Vec<Vec<u8>> = from_reader(reader, 4096).collect::<Result<_, _>>().unwrap();
        let joined: Vec<u8> = chunks.into_iter().flatten().collect();
        assert_eq!(joined, b"{\"a\":1}\n{\"a\":2}\n");
    }
}
