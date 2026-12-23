//! Reading the header of a file without the tensor data after it.

use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

use crate::limits::At;
use crate::mmap::io_err;
use crate::parser::{self, Header, Source};
use crate::{Error, ErrorKind, Gguf, Limits, Result};

/// The header of a GGUF file, for inspection only.
///
/// This is not a way to load weights. It accepts a file with tensor types
/// that [`GgufFile::open`](crate::GgufFile::open) refuses, and it can describe
/// tensors but has none of their data. Use [`GgufFile`](crate::GgufFile) for
/// that.
///
/// It reads the header into memory it owns, up to
/// [`Limits::max_header_len`], so nothing that happens to the file later
/// changes it. The length of the file does not matter.
pub struct GgufHeader {
    /// The start of the file, up to the end of the tensor-info table.
    bytes: Vec<u8>,
    header: Header,
    file_len: u64,
    limits: Limits,
}

impl GgufHeader {
    /// Reads and checks the header of `path`, with the default [`Limits`].
    ///
    /// # Errors
    ///
    /// - [`ErrorKind::Io`] when the file cannot be opened or read, or is not a
    ///   regular file.
    /// - [`ErrorKind::ShortRead`] or [`ErrorKind::FileSizeChanged`] when its
    ///   length changes during the read.
    /// - [`ErrorKind::LimitExceeded`] when it goes over one of the limits.
    /// - A parse [`Error`] when the header is invalid, or tensor data would lie
    ///   past the end of the file.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_with(path, Limits::default())
    }

    /// [`open`](Self::open) with other [`Limits`].
    pub fn open_with(path: impl AsRef<Path>, limits: Limits) -> Result<Self> {
        let path = path.as_ref();
        let file = File::open(path).map_err(|err| io_err(path, err))?;
        let meta = file.metadata().map_err(|err| io_err(path, err))?;
        // The length of a pipe or a device says nothing about its contents.
        if !meta.is_file() {
            let err = io::Error::new(io::ErrorKind::InvalidInput, "not a regular file");
            return Err(io_err(path, err));
        }
        let len = || Ok(file.metadata()?.len());
        read_unchanged(&file, len, limits, &path.display().to_string())
    }

    /// Reads and checks a header from the start of `reader`. `file_len` is the
    /// length of the whole file, which the tensor data has to fit in.
    ///
    /// From a valid file this reads the bytes up to the end of the tensor-info
    /// table and none after it. An invalid one can make it read up to 64 KiB
    /// more than it had to. It makes many small reads near the end.
    pub fn from_reader(reader: impl Read, file_len: u64, limits: Limits) -> Result<Self> {
        Self::read(reader, file_len, limits, "the header")
    }

    /// `what` is being read, for an [`ErrorKind::Io`].
    fn read(reader: impl Read, file_len: u64, limits: Limits, what: &str) -> Result<Self> {
        let mut source = Reading {
            reader,
            file_len,
            max: limits.max_header_len,
            bytes: Vec::new(),
            what,
        };
        let header = parser::parse(&mut source, limits)?;
        let bytes = source.bytes;
        Ok(GgufHeader {
            bytes,
            header,
            file_len,
            limits,
        })
    }

    /// The metadata and the tensor table. The result has no tensor data, so
    /// [`Gguf::tensor_bytes`] on it is [`ErrorKind::HeaderOnly`].
    pub fn parsed(&self) -> Result<Gguf<'_>> {
        self.header.bind(&self.bytes, None, self.limits)
    }
}

impl std::fmt::Debug for GgufHeader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GgufHeader")
            .field("header_len", &self.bytes.len())
            .field("file_len", &self.file_len)
            .finish()
    }
}

/// Reads a header from a file whose length `len` must be the same before and
/// after.
fn read_unchanged(
    reader: impl Read,
    len: impl Fn() -> io::Result<u64>,
    limits: Limits,
    path: &str,
) -> Result<GgufHeader> {
    let ask = || len().map_err(|err| reading(path, err));
    let before = ask()?;
    let header = GgufHeader::read(reader, before, limits, path)?;
    let after = ask()?;
    if after != before {
        return Err(Error {
            offset: 0,
            kind: ErrorKind::FileSizeChanged { before, after },
        });
    }
    Ok(header)
}

/// How far past the requested bytes one read may go, if a valid header has
/// that many more.
const READ_AHEAD: u64 = 64 << 10;

/// A file that is read as far as the parser asks.
struct Reading<'a, R> {
    reader: R,
    file_len: u64,
    max: u64,
    bytes: Vec<u8>,
    what: &'a str,
}

impl<R: Read> Source for Reading<'_, R> {
    fn file_len(&self) -> u64 {
        self.file_len
    }

    fn fill(&mut self, end: usize, more: u64) -> Result<()> {
        let have = self.bytes.len();
        if end <= have {
            return Ok(());
        }
        // The parser asks for nothing past the file or the limit, but its
        // hint can lie there.
        let end = end as u64;
        let ahead = end.saturating_add(more.min(READ_AHEAD));
        let end = ahead.min(self.file_len).min(self.max).max(end);
        let missing = end - have as u64;
        let at = At {
            field: "header",
            offset: have as u64,
        };
        let size = usize::try_from(missing).map_err(|_| at.out_of_memory())?;
        at.reserve(&mut self.bytes, size)?;
        self.reader
            .by_ref()
            .take(missing)
            .read_to_end(&mut self.bytes)
            .map_err(|err| reading(self.what, err))?;
        let read = self.bytes.len() as u64;
        if read < end {
            return Err(Error {
                offset: 0,
                kind: ErrorKind::ShortRead {
                    expected: self.file_len,
                    read,
                },
            });
        }
        Ok(())
    }

    fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}

fn reading(what: &str, err: io::Error) -> Error {
    Error {
        offset: 0,
        kind: ErrorKind::Io {
            message: format!("reading {what}: {err}"),
        },
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    /// The length is asked for before and after the read.
    #[test]
    fn a_file_that_changes_size_during_the_read_is_an_error() {
        let bytes = include_bytes!("../../../fuzz/corpus/parse/minimal");
        let before = bytes.len() as u64;
        let read = |after| {
            let asked = Cell::new(false);
            let len = || Ok(if asked.replace(true) { after } else { before });
            read_unchanged(&bytes[..], len, Limits::default(), "x")
        };
        read(before).unwrap();
        for after in [before - 1, before + 1] {
            let kind = ErrorKind::FileSizeChanged { before, after };
            assert_eq!(read(after).unwrap_err().kind, kind);
        }
    }
}
