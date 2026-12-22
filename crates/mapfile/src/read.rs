//! Reading a whole file into owned memory.

use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

/// Why [`read_file`] returned no bytes.
#[derive(Debug)]
pub enum ReadError {
    /// Opening or reading the file, or asking for its length, failed, or it
    /// is not a regular file.
    Io(io::Error),
    /// The file is longer than the caller's limit. Nothing was allocated or
    /// read.
    TooLarge { len: u64, limit: u64 },
    /// The allocator refused a buffer of the file's length, or the target
    /// cannot address that many bytes. Nothing was read.
    AllocationRefused { len: u64 },
    /// The file ended before the length it had when it was opened.
    ShortRead { expected: u64, read: u64 },
    /// All the bytes arrived, but the file had another length afterwards.
    SizeChanged { before: u64, after: u64 },
}

impl From<io::Error> for ReadError {
    fn from(err: io::Error) -> Self {
        ReadError::Io(err)
    }
}

/// Reads all of `path` into a buffer that the caller owns.
///
/// `max_len` is checked against the length of the open file before anything is
/// allocated. That limit is the real protection against a file that is too
/// large: an operating system can grant more memory than it can back, so
/// [`ReadError::AllocationRefused`] alone does not keep the process alive.
///
/// Nothing that happens to the file after this returns can change the bytes.
/// A write during the read that keeps the length can leave a mix of old and
/// new bytes, and is not detected.
///
/// The page cache can hold a second copy of the file while it is read and
/// afterwards.
pub fn read_file(path: &Path, max_len: u64) -> Result<Vec<u8>, ReadError> {
    let mut file = File::open(path)?;
    // The length of a pipe or a device says nothing about its contents.
    if !file.metadata()?.is_file() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "not a regular file").into());
    }
    read_source(&mut file, max_len)
}

/// Something to read that knows its length, so that the tests can change the
/// length during a read.
trait Source: Read {
    fn len(&self) -> io::Result<u64>;
}

impl Source for File {
    fn len(&self) -> io::Result<u64> {
        Ok(self.metadata()?.len())
    }
}

fn read_source(source: &mut impl Source, max_len: u64) -> Result<Vec<u8>, ReadError> {
    let len = source.len()?;
    if len > max_len {
        return Err(ReadError::TooLarge {
            len,
            limit: max_len,
        });
    }
    let mut bytes = Vec::new();
    usize::try_from(len)
        .ok()
        .and_then(|size| bytes.try_reserve_exact(size).ok())
        .ok_or(ReadError::AllocationRefused { len })?;
    // `take` keeps a growing file from growing the buffer.
    source.by_ref().take(len).read_to_end(&mut bytes)?;
    let read = bytes.len() as u64;
    if read < len {
        return Err(ReadError::ShortRead {
            expected: len,
            read,
        });
    }
    let after = source.len()?;
    if after != len {
        return Err(ReadError::SizeChanged { before: len, after });
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use std::fs::File;
    use std::io::{self, Read};

    use super::{ReadError, Source, read_source};

    /// A source with a scripted length before and after the read.
    struct Script {
        lens: [u64; 2],
        asked: std::cell::Cell<usize>,
        data: Vec<u8>,
        at: usize,
        reads: usize,
    }

    impl Script {
        fn new(before: u64, after: u64, data: &[u8]) -> Self {
            Script {
                lens: [before, after],
                asked: std::cell::Cell::new(0),
                data: data.to_vec(),
                at: 0,
                reads: 0,
            }
        }
    }

    impl Read for Script {
        /// At most 7 bytes per call, and every third call is interrupted.
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            self.reads += 1;
            if self.reads.is_multiple_of(3) {
                return Err(io::ErrorKind::Interrupted.into());
            }
            let rest = &self.data[self.at..];
            let n = rest.len().min(buf.len()).min(7);
            buf[..n].copy_from_slice(&rest[..n]);
            self.at += n;
            Ok(n)
        }
    }

    impl Source for Script {
        fn len(&self) -> io::Result<u64> {
            let i = self.asked.replace(1);
            Ok(self.lens[i])
        }
    }

    #[test]
    fn partial_and_interrupted_reads_are_continued() {
        let data: Vec<u8> = (0..100).collect();
        let mut source = Script::new(100, 100, &data);
        assert_eq!(read_source(&mut source, 100).unwrap(), data);
    }

    #[test]
    fn an_early_end_is_a_short_read() {
        let err = read_source(&mut Script::new(100, 100, &[1; 60]), 100).unwrap_err();
        assert!(
            matches!(
                err,
                ReadError::ShortRead {
                    expected: 100,
                    read: 60
                }
            ),
            "{err:?}"
        );
    }

    #[test]
    fn the_read_stops_at_the_checked_length() {
        let mut source = Script::new(60, 60, &[1; 100]);
        assert_eq!(read_source(&mut source, 60).unwrap(), [1; 60]);
        assert_eq!(source.at, 60);
    }

    #[test]
    fn nothing_is_read_from_a_source_over_the_limit() {
        let mut source = Script::new(u64::MAX, u64::MAX, &[1; 60]);
        let err = read_source(&mut source, u64::MAX - 1).unwrap_err();
        // An allocation of that size is refused too, so this error shows that
        // the limit comes first.
        assert!(matches!(err, ReadError::TooLarge { .. }), "{err:?}");
        assert_eq!(source.reads, 0);
    }

    #[test]
    fn a_refused_allocation_is_an_error() {
        let mut source = Script::new(u64::MAX, u64::MAX, &[1; 60]);
        let err = read_source(&mut source, u64::MAX).unwrap_err();
        assert!(
            matches!(err, ReadError::AllocationRefused { len: u64::MAX }),
            "{err:?}"
        );
        assert_eq!(source.reads, 0);
    }

    /// A real file that gets another length just before its first read.
    struct Resized {
        file: File,
        to: Option<u64>,
    }

    impl Read for Resized {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            if let Some(len) = self.to.take() {
                self.file.set_len(len)?;
            }
            self.file.read(buf)
        }
    }

    impl Source for Resized {
        fn len(&self) -> io::Result<u64> {
            Source::len(&self.file)
        }
    }

    fn read_resized(tag: &str, to: u64) -> Result<Vec<u8>, ReadError> {
        let path =
            std::env::temp_dir().join(format!("scribe-resized-{tag}-{}", std::process::id()));
        std::fs::write(&path, [7; 1000]).unwrap();
        let file = File::options().read(true).write(true).open(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        read_source(&mut Resized { file, to: Some(to) }, 1000)
    }

    #[test]
    fn a_file_that_changes_size_during_the_read_is_an_error() {
        assert_eq!(read_resized("same", 1000).unwrap(), [7; 1000]);
        let cut = read_resized("cut", 400).unwrap_err();
        assert!(
            matches!(
                cut,
                ReadError::ShortRead {
                    expected: 1000,
                    read: 400
                }
            ),
            "{cut:?}"
        );
        let grown = read_resized("grown", 1001).unwrap_err();
        assert!(
            matches!(
                grown,
                ReadError::SizeChanged {
                    before: 1000,
                    after: 1001
                }
            ),
            "{grown:?}"
        );
    }

    /// The bytes all arrive, and then the file is cut.
    #[test]
    fn a_file_cut_behind_the_read_is_an_error() {
        let err = read_source(&mut Script::new(60, 20, &[1; 60]), 100).unwrap_err();
        assert!(
            matches!(
                err,
                ReadError::SizeChanged {
                    before: 60,
                    after: 20
                }
            ),
            "{err:?}"
        );
    }
}
