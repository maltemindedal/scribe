//! A GGUF file by path: in owned memory, or mapped through `mapfile`.

use std::collections::HashMap;
use std::path::Path;

use mapfile::{Mapped, ReadError};

use crate::limits::At;
use crate::{Error, ErrorKind, GgmlType, Gguf, Limits, Result};

/// The longest file that [`GgufFile::open`] reads: 4 GiB.
///
/// Set [`LoadOptions::max_file_len`] to load a longer one.
pub const DEFAULT_MAX_FILE_LEN: u64 = 4 << 30;

/// Options for [`GgufFile::open_with`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoadOptions {
    /// The longest file to read, in bytes. A longer one is
    /// [`ErrorKind::FileTooLarge`], before anything is allocated or read.
    ///
    /// Keep it below the memory that is free. An operating system can grant
    /// more than it can back, so a refused allocation is not enough to keep
    /// the process alive.
    pub max_file_len: u64,
    /// What parsing the header may cost.
    pub limits: Limits,
}

impl Default for LoadOptions {
    fn default() -> Self {
        LoadOptions {
            max_file_len: DEFAULT_MAX_FILE_LEN,
            limits: Limits::default(),
        }
    }
}

/// Options for [`GgufFile::map_with`].
///
/// The default maps the file without prefaulting it. Parsing the header
/// faults only the header pages.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MapOptions {
    /// Prefault the whole file inside `map_with`.
    ///
    /// The process resident set then grows by about the file size. Which
    /// targets honour it is in [`mapfile::Mapped::open`].
    pub populate: bool,
    /// What parsing the header may cost.
    pub limits: Limits,
}

/// Where a [`GgufFile`] keeps the bytes of the file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Storage {
    /// A copy in this process's memory.
    Owned,
    /// A read-only private mapping, under the
    /// [file contract](mapfile::Mapped#file-contract).
    Mapped,
}

enum Bytes {
    Owned(Vec<u8>),
    Mapped(Mapped),
}

/// A GGUF file whose bytes this value owns, in memory or as a mapping.
///
/// [`open`](Self::open) reads the file into memory. [`map`](Self::map) maps
/// it, and the caller accepts a file contract. [`storage`](Self::storage)
/// says which one a value uses. Every other method works on both, except the
/// advice and [`lock`](Self::lock).
///
/// Opening parses the header once and keeps a tensor table: name, ggml type,
/// and absolute byte range. [`tensor_bytes`](Self::tensor_bytes) and
/// [`tensor_blocks`](Self::tensor_blocks) use that table. [`parsed`](Self::parsed)
/// walks the header again when a caller wants metadata views. All views borrow
/// this value, so they cannot outlive the bytes:
///
/// ```no_run
/// let file = gguf::GgufFile::open("model.gguf")?;
/// let weights = file.tensor_bytes("output.weight")?;
/// println!("{}", weights.len());
/// drop(file);
/// # Ok::<(), gguf::Error>(())
/// ```
///
/// ```compile_fail,E0505
/// let file = gguf::GgufFile::open("model.gguf")?;
/// let weights = file.tensor_bytes("output.weight")?;
/// drop(file);
/// println!("{}", weights.len());
/// # Ok::<(), gguf::Error>(())
/// ```
pub struct GgufFile {
    bytes: Bytes,
    tensors: HashMap<String, TensorLoc>,
    limits: Limits,
}

/// Where one tensor's bytes sit in the file.
///
/// Owned, so the table does not borrow the file. The names are copied out of
/// the header when it is opened. The weight bytes are not.
#[derive(Clone, Copy)]
struct TensorLoc {
    ggml_type: GgmlType,
    start: u64,
    len: u64,
}

/// One entry of the tensor table, without the text of the name.
#[cfg(test)]
pub(crate) const TABLE_ENTRY_BYTES: usize = size_of::<(String, TensorLoc)>();

impl std::fmt::Debug for GgufFile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GgufFile")
            .field("storage", &self.storage())
            .field("len", &self.bytes().len())
            .finish()
    }
}

impl GgufFile {
    /// Reads `path` into memory, then parses the header.
    ///
    /// Nothing that happens to the file afterwards changes the bytes. This
    /// takes free memory for the whole file, and always reads all of it. The
    /// longest file it accepts is [`DEFAULT_MAX_FILE_LEN`].
    ///
    /// # Errors
    ///
    /// - [`ErrorKind::Io`] when the file cannot be opened or read.
    /// - [`ErrorKind::FileTooLarge`] when it is over the limit, and
    ///   [`ErrorKind::AllocationRefused`] when there is no memory for it.
    /// - [`ErrorKind::ShortRead`] or [`ErrorKind::FileSizeChanged`] when its
    ///   length changes during the read.
    /// - [`ErrorKind::LimitExceeded`] when the header goes over one of the
    ///   default [`Limits`].
    /// - A parse [`Error`] when the header is invalid.
    /// - [`ErrorKind::UnsupportedTensorTypes`] when the file contains a tensor
    ///   type Scribe cannot load yet. That error lists every such type, in the
    ///   order the tensors appear.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_with(path, LoadOptions::default())
    }

    /// [`open`](Self::open) with [`LoadOptions`].
    pub fn open_with(path: impl AsRef<Path>, options: LoadOptions) -> Result<Self> {
        let path = path.as_ref();
        let bytes =
            mapfile::read_file(path, options.max_file_len).map_err(|err| read_err(path, err))?;
        Self::new(Bytes::Owned(bytes), options.limits)
    }

    /// Maps `path` read-only and private, then parses the header from the
    /// mapping.
    ///
    /// Pages are read when they are first used, and the page cache holds the
    /// only copy. The file has no length limit, because nothing is allocated for
    /// it. The header has the default [`Limits`].
    ///
    /// # File contract
    ///
    /// Nothing may truncate or write the file while this value is alive. The
    /// result of truncation depends on the platform. `SIGBUS` on a later
    /// access, which kills the process, is one possible result, so do not rely
    /// on a crash to reveal a truncated file. A write, by this process or
    /// another, is undefined behaviour for the slices this type returns.
    /// `MAP_PRIVATE` with `PROT_READ` does not take a private copy of the bytes.
    ///
    /// This is a safe function all the same. The obligation is on whoever
    /// controls the file system, and no code at a call site can check or
    /// discharge it, so an `unsafe` block there would prove nothing. See
    /// [`mapfile::Mapped`], which holds the one `unsafe` block, and
    /// ADR 0004.
    ///
    /// # Errors
    ///
    /// Returns an [`ErrorKind::Io`] when the file cannot be opened or mapped.
    /// The header errors are those of [`open`](Self::open).
    pub fn map(path: impl AsRef<Path>) -> Result<Self> {
        Self::map_with(path, MapOptions::default())
    }

    /// [`map`](Self::map) with [`MapOptions`].
    ///
    /// The file contract of [`map`](Self::map) applies.
    pub fn map_with(path: impl AsRef<Path>, options: MapOptions) -> Result<Self> {
        let path = path.as_ref();
        let map = Mapped::open(path, options.populate).map_err(|err| io_err(path, err))?;
        Self::new(Bytes::Mapped(map), options.limits)
    }

    fn new(bytes: Bytes, limits: Limits) -> Result<Self> {
        let mut file = GgufFile {
            bytes,
            tensors: HashMap::new(),
            limits,
        };
        let parsed = file.parsed()?;
        let unsupported = parsed.unsupported_types();
        if !unsupported.is_empty() {
            return Err(Error {
                offset: 0,
                kind: ErrorKind::UnsupportedTensorTypes { types: unsupported },
            });
        }
        file.tensors = tensor_table(&parsed)?;
        Ok(file)
    }

    /// Where the bytes are.
    pub fn storage(&self) -> Storage {
        match self.bytes {
            Bytes::Owned(_) => Storage::Owned,
            Bytes::Mapped(_) => Storage::Mapped,
        }
    }

    /// The bytes of the whole file.
    ///
    /// [`Gguf::parse`](crate::Gguf::parse) of this slice borrows `self`. Parse
    /// once and keep the [`Gguf`](crate::Gguf) when metadata is needed more
    /// than once. [`parsed`](Self::parsed) walks the header on every call.
    pub fn bytes(&self) -> &[u8] {
        match &self.bytes {
            Bytes::Owned(bytes) => bytes,
            Bytes::Mapped(map) => map,
        }
    }

    /// Parses the header.
    ///
    /// Each call walks the header again. Tensor lookup does not. The borrows
    /// in the returned value are tied to `self`, and the walk does not copy
    /// tensor bytes. The header is already resident after opening. The
    /// [`Limits`] are those the file was opened with.
    pub fn parsed(&self) -> Result<Gguf<'_>> {
        Gguf::parse_with(self.bytes(), self.limits)
    }

    /// Bytes of the named tensor. The slice points into [`bytes`](Self::bytes).
    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8]> {
        let loc = self.loc(name)?;
        self.bytes_at(loc, name)
    }

    /// Blocks of the named tensor.
    ///
    /// Fails when the tensor is missing, when its ggml type is not `B`, or
    /// when its byte length is not a multiple of the block size.
    pub fn tensor_blocks<B: kernels::Block>(&self, name: &str) -> Result<&[B]> {
        let loc = self.loc(name)?;
        let bytes = self.bytes_at(loc, name)?;
        crate::view_blocks(name, loc.ggml_type, bytes)
    }

    /// Bytes of `output.weight`, or of `token_embd.weight` when the file has
    /// no `output.weight`.
    ///
    /// The fallback is the tied-embedding case (Qwen3-0.6B). The returned
    /// slice is the tensor's own bytes, not a copy.
    pub fn output_weight(&self) -> Result<&[u8]> {
        let name = if self.tensors.contains_key("output.weight") {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        self.tensor_bytes(name)
    }

    fn loc(&self, name: &str) -> Result<TensorLoc> {
        self.tensors.get(name).copied().ok_or_else(|| Error {
            offset: 0,
            kind: ErrorKind::UnknownTensor {
                name: name.to_owned(),
            },
        })
    }

    fn bytes_at(&self, loc: TensorLoc, name: &str) -> Result<&[u8]> {
        crate::slice_range(self.bytes(), loc.start, loc.len).ok_or_else(|| Error {
            offset: loc.start,
            kind: ErrorKind::TensorDataOutOfBounds {
                name: name.to_owned(),
            },
        })
    }

    /// The mapping, or [`ErrorKind::NotMapped`] for owned memory.
    fn mapped(&self, operation: &'static str) -> Result<&Mapped> {
        match &self.bytes {
            Bytes::Mapped(map) => Ok(map),
            Bytes::Owned(_) => Err(Error {
                offset: 0,
                kind: ErrorKind::NotMapped { operation },
            }),
        }
    }

    /// `madvise(MADV_WILLNEED)` over the whole mapping.
    ///
    /// This asks the kernel to read the file in. It is not used by
    /// [`map`](Self::map). On owned memory it is [`ErrorKind::NotMapped`].
    pub fn advise_willneed(&self) -> Result<()> {
        const WHAT: &str = "madvise(WILLNEED)";
        self.mapped(WHAT)?
            .advise_willneed()
            .map_err(|err| io_msg(WHAT, err))
    }

    /// `madvise(MADV_POPULATE_READ)` over the whole mapping.
    ///
    /// This prefaults every page. Which targets honour it is in
    /// [`mapfile::Mapped::advise_populate_read`]. On owned memory it is
    /// [`ErrorKind::NotMapped`].
    pub fn advise_populate_read(&self) -> Result<()> {
        const WHAT: &str = "madvise(POPULATE_READ)";
        self.mapped(WHAT)?
            .advise_populate_read()
            .map_err(|err| io_msg(WHAT, err))
    }

    /// `madvise(MADV_HUGEPAGE)` over the whole mapping.
    ///
    /// A kernel that rejects the advice is ignored. Huge pages are
    /// best-effort, so this also does nothing on owned memory. Which targets
    /// honour it is in [`mapfile::Mapped::advise_hugepage`].
    pub fn advise_hugepage(&self) {
        if let Bytes::Mapped(map) = &self.bytes {
            map.advise_hugepage();
        }
    }

    /// `mlock` the whole mapping.
    ///
    /// Fails when the process is not allowed to lock that many bytes, and
    /// with [`ErrorKind::NotMapped`] on owned memory.
    pub fn lock(&self) -> Result<()> {
        const WHAT: &str = "mlock";
        self.mapped(WHAT)?.lock().map_err(|err| io_msg(WHAT, err))
    }
}

fn tensor_table(parsed: &Gguf<'_>) -> Result<HashMap<String, TensorLoc>> {
    let mut table = HashMap::new();
    let at = At {
        field: "header.tensor_count",
        offset: 0,
    };
    table
        .try_reserve(parsed.tensors().len())
        .map_err(|_| at.out_of_memory())?;
    for tensor in parsed.tensors() {
        let loc = TensorLoc {
            ggml_type: tensor.ggml_type,
            // `parse` checked that this is inside the file.
            start: parsed.tensor_data_offset().saturating_add(tensor.offset),
            len: tensor.size,
        };
        table.insert(tensor.name.to_owned(), loc);
    }
    Ok(table)
}

fn read_err(path: &Path, err: ReadError) -> Error {
    let kind = match err {
        ReadError::Io(err) => return io_err(path, err),
        ReadError::TooLarge { len, limit } => ErrorKind::FileTooLarge { len, limit },
        ReadError::AllocationRefused { len } => ErrorKind::AllocationRefused { len },
        ReadError::ShortRead { expected, read } => ErrorKind::ShortRead { expected, read },
        ReadError::SizeChanged { before, after } => ErrorKind::FileSizeChanged { before, after },
    };
    Error { offset: 0, kind }
}

pub(crate) fn io_err(path: &Path, err: std::io::Error) -> Error {
    io_msg(&format!("opening {}", path.display()), err)
}

fn io_msg(what: &str, err: std::io::Error) -> Error {
    Error {
        offset: 0,
        kind: ErrorKind::Io {
            message: format!("{what}: {err}"),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The errors that need a file to change during the read, or an allocator
    /// that refuses. `mapfile` tests when they happen.
    #[test]
    fn read_errors_keep_their_type_and_values() {
        for (from, kind, text) in [
            (
                ReadError::AllocationRefused { len: 9 },
                ErrorKind::AllocationRefused { len: 9 },
                "no memory for the 9 bytes of the file",
            ),
            (
                ReadError::ShortRead {
                    expected: 9,
                    read: 4,
                },
                ErrorKind::ShortRead {
                    expected: 9,
                    read: 4,
                },
                "the file ended after 4 of 9 bytes: it was cut while it was read",
            ),
            (
                ReadError::SizeChanged {
                    before: 9,
                    after: 12,
                },
                ErrorKind::FileSizeChanged {
                    before: 9,
                    after: 12,
                },
                "the file went from 9 to 12 bytes while it was read",
            ),
        ] {
            let err = read_err(Path::new("model.gguf"), from);
            assert_eq!(err, Error { offset: 0, kind });
            assert_eq!(err.to_string(), text);
        }
    }
}
