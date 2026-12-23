use std::fmt;

/// A failure to open or parse a file, with the byte offset where it was
/// detected.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error {
    /// Byte offset in the input where the problem was found.
    pub offset: u64,
    /// What went wrong.
    pub kind: ErrorKind,
}

/// What went wrong. Field names are dotted paths such as `"kv.key"` or
/// `"tensor.dims"`. A key or name from the file is cut after
/// [`Limits::max_quoted_len`](crate::Limits::max_quoted_len) bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ErrorKind {
    /// The input ended while reading `field`.
    Truncated {
        field: &'static str,
        needed: u64,
    },
    BadMagic([u8; 4]),
    /// The version reads as a huge number, which is what a big-endian file
    /// looks like on a little-endian reader.
    BigEndian,
    UnsupportedVersion(u32),
    /// A count is larger than the remaining bytes could possibly hold.
    CountTooLarge {
        field: &'static str,
        count: u64,
    },
    /// A string is longer than the 1 GiB cap llama.cpp uses.
    StringTooLong {
        field: &'static str,
        len: u64,
    },
    /// An array has more than 2^30 elements, llama.cpp's
    /// `GGUF_MAX_ARRAY_ELEMENTS` cap.
    ArrayTooLong {
        key: String,
        len: u64,
    },
    InvalidUtf8 {
        field: &'static str,
    },
    /// A metadata key or tensor name contains a NUL byte. `offset` is that
    /// byte.
    ContainsNul {
        field: &'static str,
    },
    EmptyKey,
    DuplicateKey(String),
    InvalidValueType {
        key: String,
        type_id: u32,
    },
    NestedArray {
        key: String,
    },
    /// A bool was neither 0 nor 1.
    InvalidBool {
        key: String,
        byte: u8,
    },
    /// `general.alignment` is not a `u32`.
    AlignmentWrongType,
    /// `general.alignment` is zero or not a power of two.
    BadAlignment(u32),
    /// Tensor names must be shorter than 64 bytes (ggml's `GGML_MAX_NAME`).
    TensorNameTooLong {
        name: String,
        /// Of the whole name, which `name` may have only the start of.
        len: u64,
    },
    DuplicateTensorName(String),
    TooManyDims {
        name: String,
        n_dims: u32,
    },
    /// A dimension does not fit in an `i64`, as ggml requires.
    DimOutOfRange {
        name: String,
        dim: u64,
    },
    /// The element count or byte size overflows.
    ShapeOverflow {
        name: String,
    },
    UnknownGgmlType {
        name: String,
        type_id: u32,
    },
    /// `ne[0]` is not a multiple of the type's block size.
    RowNotBlockAligned {
        name: String,
        ne0: u64,
        block_size: u64,
    },
    /// Tensor data must be laid out in info order, each tensor starting at
    /// the previous one's end rounded up to the alignment.
    TensorOffsetMismatch {
        name: String,
        offset: u64,
        expected: u64,
    },
    /// The tensor's bytes run past the end of the input.
    TensorDataOutOfBounds {
        name: String,
    },
    /// No tensor has this name.
    UnknownTensor {
        name: String,
    },
    /// The header of the file was read, but not the data of this tensor.
    HeaderOnly {
        name: String,
    },
    /// `tensor_blocks` was asked for a block type other than the tensor's.
    TensorTypeMismatch {
        name: String,
        expected: crate::GgmlType,
        actual: crate::GgmlType,
    },
    /// A tensor's byte length is not a multiple of the block size.
    BlockLength {
        name: String,
        len: u64,
        block_size: u64,
    },
    /// Reading `field` would go over a [limit](crate::Limits). The file can
    /// still be valid GGUF.
    ///
    /// `offset` is where the field is, or the count or length that asks for
    /// too much. It is 0 for a header card.
    LimitExceeded {
        field: &'static str,
        /// The name of the field of [`Limits`](crate::Limits).
        limit: &'static str,
        /// What `field` needs, together with everything before it that counts
        /// towards the same limit.
        needed: u64,
        max: u64,
    },
    /// The allocator refused the memory for `field`.
    OutOfMemory {
        field: &'static str,
    },
    /// The file contains tensor types Scribe cannot load yet.
    ///
    /// `types` is every such type, once, in the order the tensors appear.
    UnsupportedTensorTypes {
        types: Vec<crate::GgmlType>,
    },
    /// Opening, reading, mapping, advising, or locking the file failed.
    ///
    /// `offset` is 0. The message is `<operation>: <OS error>`, with no GGUF
    /// prefix. Open, read and mmap failures all use `opening <path>`. Advise
    /// and lock failures use `madvise(WILLNEED)`, `madvise(POPULATE_READ)`, or
    /// `mlock`.
    Io {
        message: String,
    },
    /// The file is longer than the limit for owned memory. Nothing was
    /// allocated or read. `offset` is 0, as in the next four.
    FileTooLarge {
        len: u64,
        limit: u64,
    },
    /// The allocator refused the memory for the file. Nothing was read.
    AllocationRefused {
        len: u64,
    },
    /// The file ended before the length it had when it was opened.
    ShortRead {
        expected: u64,
        read: u64,
    },
    /// The length of the file changed while it was read.
    FileSizeChanged {
        before: u64,
        after: u64,
    },
    /// The operation needs a mapping, and the file is in owned memory.
    NotMapped {
        operation: &'static str,
    },
    /// `Block::ID` is not a ggml type id.
    UnknownBlockId {
        id: u32,
    },
}

fn write_invalid(
    f: &mut fmt::Formatter<'_>,
    offset: u64,
    detail: fmt::Arguments<'_>,
) -> fmt::Result {
    write!(f, "invalid GGUF at byte {offset}: {detail}")
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use ErrorKind::*;
        match &self.kind {
            Io { message } => f.write_str(message),
            FileTooLarge { len, limit } => write!(
                f,
                "the file is {len} bytes, over the limit of {limit} bytes for owned memory"
            ),
            AllocationRefused { len } => {
                write!(f, "no memory for the {len} bytes of the file")
            }
            ShortRead { expected, read } => write!(
                f,
                "the file ended after {read} of {expected} bytes: it was cut while it was read"
            ),
            FileSizeChanged { before, after } => write!(
                f,
                "the file went from {before} to {after} bytes while it was read"
            ),
            LimitExceeded {
                field,
                limit,
                needed,
                max,
            } => write!(
                f,
                "{field} needs {needed}, over the limit {limit} = {max}, at byte {}",
                self.offset
            ),
            OutOfMemory { field } => {
                write!(f, "no memory for {field} at byte {}", self.offset)
            }
            HeaderOnly { name } => write!(
                f,
                "the data of tensor '{name}' was not read, only the header"
            ),
            NotMapped { operation } => write!(
                f,
                "{operation} needs a mapped file, and this one is in owned memory"
            ),
            Truncated { field, needed } => write_invalid(
                f,
                self.offset,
                format_args!("file ends while reading {field} ({needed} more bytes needed)"),
            ),
            BadMagic(m) => write_invalid(
                f,
                self.offset,
                format_args!("bad magic {m:02x?}, expected \"GGUF\""),
            ),
            BigEndian => write_invalid(
                f,
                self.offset,
                format_args!("big-endian GGUF files are not supported"),
            ),
            UnsupportedVersion(v) => write_invalid(
                f,
                self.offset,
                format_args!("unsupported GGUF version {v} (supported: 2, 3)"),
            ),
            CountTooLarge { field, count } => write_invalid(
                f,
                self.offset,
                format_args!("{field} count {count} exceeds what the remaining bytes can hold"),
            ),
            StringTooLong { field, len } => write_invalid(
                f,
                self.offset,
                format_args!("{field} string length {len} exceeds 1 GiB"),
            ),
            ArrayTooLong { key, len } => write_invalid(
                f,
                self.offset,
                format_args!("array '{key}' length {len} exceeds 2^30"),
            ),
            InvalidUtf8 { field } => {
                write_invalid(f, self.offset, format_args!("{field} is not valid UTF-8"))
            }
            ContainsNul { field } => {
                write_invalid(f, self.offset, format_args!("{field} contains a NUL byte"))
            }
            EmptyKey => write_invalid(f, self.offset, format_args!("empty metadata key")),
            DuplicateKey(k) => {
                write_invalid(f, self.offset, format_args!("duplicate metadata key '{k}'"))
            }
            InvalidValueType { key, type_id } => write_invalid(
                f,
                self.offset,
                format_args!("key '{key}' has invalid value type {type_id}"),
            ),
            NestedArray { key } => write_invalid(
                f,
                self.offset,
                format_args!("key '{key}' is a nested array"),
            ),
            InvalidBool { key, byte } => write_invalid(
                f,
                self.offset,
                format_args!("key '{key}' has bool byte {byte}, not 0 or 1"),
            ),
            AlignmentWrongType => write_invalid(
                f,
                self.offset,
                format_args!("general.alignment is not a u32"),
            ),
            BadAlignment(a) => write_invalid(
                f,
                self.offset,
                format_args!("alignment {a} is not a power of two"),
            ),
            TensorNameTooLong { name, len } => write_invalid(
                f,
                self.offset,
                format_args!("tensor name '{name}' is {len} bytes, max is 63"),
            ),
            DuplicateTensorName(n) => {
                write_invalid(f, self.offset, format_args!("duplicate tensor name '{n}'"))
            }
            TooManyDims { name, n_dims } => write_invalid(
                f,
                self.offset,
                format_args!("tensor '{name}' has {n_dims} dimensions, max is 4"),
            ),
            DimOutOfRange { name, dim } => write_invalid(
                f,
                self.offset,
                format_args!("tensor '{name}' dimension {dim} does not fit in i64"),
            ),
            ShapeOverflow { name } => write_invalid(
                f,
                self.offset,
                format_args!("tensor '{name}' size overflows"),
            ),
            UnknownGgmlType { name, type_id } => write_invalid(
                f,
                self.offset,
                format_args!("tensor '{name}' has unknown ggml type {type_id}"),
            ),
            RowNotBlockAligned {
                name,
                ne0,
                block_size,
            } => write_invalid(
                f,
                self.offset,
                format_args!(
                    "tensor '{name}' has {ne0} elements per row, not a multiple of block size {block_size}"
                ),
            ),
            TensorOffsetMismatch {
                name,
                offset,
                expected,
            } => write_invalid(
                f,
                self.offset,
                format_args!("tensor '{name}' has offset {offset}, expected {expected}"),
            ),
            TensorDataOutOfBounds { name } => write_invalid(
                f,
                self.offset,
                format_args!("tensor '{name}' data runs past the end of the file"),
            ),
            UnknownTensor { name } => {
                write_invalid(f, self.offset, format_args!("tensor '{name}' not found"))
            }
            TensorTypeMismatch {
                name,
                expected,
                actual,
            } => write_invalid(
                f,
                self.offset,
                format_args!("tensor '{name}' is {actual}, not {expected}"),
            ),
            BlockLength {
                name,
                len,
                block_size,
            } => write_invalid(
                f,
                self.offset,
                format_args!(
                    "tensor '{name}' is {len} bytes, not a multiple of block size {block_size}"
                ),
            ),
            UnsupportedTensorTypes { types } => {
                write!(
                    f,
                    "invalid GGUF at byte {}: unsupported tensor types:",
                    self.offset
                )?;
                for ty in types {
                    write!(f, " {ty}")?;
                }
                Ok(())
            }
            UnknownBlockId { id } => write_invalid(
                f,
                self.offset,
                format_args!("block type id {id} is not a ggml type"),
            ),
        }
    }
}

impl std::error::Error for Error {}

/// Result type for GGUF parsing.
pub type Result<T> = std::result::Result<T, Error>;
