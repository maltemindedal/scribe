//! GGUF file parsing and read-only tensor views.
//!
//! This crate has no `unsafe`. The workspace forbids it everywhere except
//! `kernels` and `mapfile`.
//!
//! [`Gguf::parse`] reads a GGUF v2/v3 header, metadata and tensor-info table
//! from any byte slice, treating the input as hostile. [`GgufFile::open`]
//! reads a file into memory and parses that, and [`GgufFile::map`] maps it
//! instead. [`GgufHeader`] reads only the header of a file. [`Limits`] bounds
//! what a header may cost. The parsing rules follow
//! `gguf.cpp` in llama.cpp b11576, the build pinned in `tools/llama.cpp/PIN`:
//! every count is checked against the remaining bytes before anything is
//! allocated, all offset arithmetic is checked, and tensor data must be laid
//! out in info order with no gaps.
//!
//! A few rules are stricter than that build: strings must be valid UTF-8
//! (some community files may contain invalid sequences), keys and tensor
//! names must not contain a NUL byte, bools must be 0 or 1, and all tensor
//! data must lie inside the input, even when only the header is wanted. Two
//! are less strict: the padding after the last tensor's data may be missing,
//! and a zero dimension may follow a running product between `i64::MAX` and
//! `u64::MAX`. Versions 2 and 3 are accepted, as in llama.cpp; their
//! little-endian layouts are identical.
//!
//! [`card::to_json`] renders a header card as JSON. That card is not
//! `scribe info`.
#![forbid(unsafe_code)]

pub mod card;
mod error;
mod ggml_type;
mod header;
mod limits;
mod mmap;
mod parser;
mod value;

use std::collections::HashMap;

use parser::MAX_DIMS;

pub use error::{Error, ErrorKind, Result};
pub use ggml_type::GgmlType;
pub use header::GgufHeader;
pub use limits::Limits;
pub use mmap::{DEFAULT_MAX_FILE_LEN, GgufFile, LoadOptions, MapOptions, Storage};
pub use value::{Array, Strings, Value, ValueType};

/// Tensor-data alignment when `general.alignment` is absent.
pub const DEFAULT_ALIGNMENT: u32 = 32;
/// Metadata key that overrides [`DEFAULT_ALIGNMENT`].
pub const ALIGNMENT_KEY: &str = "general.alignment";

/// A parsed GGUF file borrowing from its bytes.
///
/// It keeps the bytes it was parsed from, so the tensor methods cannot be
/// given those of another file. One from [`GgufHeader::parsed`] has no tensor
/// data. It describes the tensors, and those methods return
/// [`ErrorKind::HeaderOnly`].
pub struct Gguf<'a> {
    version: u32,
    kvs: Vec<(&'a str, Value<'a>)>,
    kv_index: HashMap<&'a str, usize>,
    tensors: Vec<TensorInfo<'a>>,
    tensor_index: HashMap<&'a str, usize>,
    alignment: u32,
    tensor_data_offset: u64,
    /// The whole file, or `None` when only the header is there.
    file: Option<&'a [u8]>,
    limits: Limits,
}

impl std::fmt::Debug for Gguf<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Gguf")
            .field("version", &self.version)
            .field("kvs", &self.kvs.len())
            .field("tensors", &self.tensors.len())
            .field("tensor_data_offset", &self.tensor_data_offset)
            .field("file_len", &self.file.map(<[u8]>::len))
            .finish()
    }
}

/// One entry of the tensor-info table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorInfo<'a> {
    /// Tensor name, unique within the file and shorter than 64 bytes.
    pub name: &'a str,
    n_dims: u32,
    ne: [u64; MAX_DIMS as usize],
    /// Element type of the tensor data.
    pub ggml_type: GgmlType,
    /// Offset of the tensor's data relative to [`Gguf::tensor_data_offset`].
    pub offset: u64,
    /// Size of the tensor's data in bytes.
    pub size: u64,
}

impl TensorInfo<'_> {
    /// Dimensions in ggml order: `dims()[0]` is the contiguous dimension, so a
    /// PyTorch `[out, in]` weight appears as `[in, out]`.
    pub fn dims(&self) -> &[u64] {
        &self.ne[..self.n_dims as usize]
    }

    /// Total number of elements, the product of [`dims`](Self::dims).
    pub fn n_elements(&self) -> u64 {
        // Checked at parse time not to overflow.
        self.ne.iter().product()
    }
}

impl<'a> Gguf<'a> {
    /// Parses the header, metadata and tensor-info table of a GGUF file, and
    /// checks that every tensor's data lies inside `data`, which is the whole
    /// file. The default [`Limits`] apply.
    pub fn parse(data: &'a [u8]) -> Result<Self> {
        Self::parse_with(data, Limits::default())
    }

    /// [`parse`](Self::parse) with other [`Limits`].
    pub fn parse_with(data: &'a [u8], limits: Limits) -> Result<Self> {
        let mut src = data;
        parser::parse(&mut src, limits)?.bind(data, Some(data), limits)
    }

    /// GGUF format version: 2 or 3.
    pub fn version(&self) -> u32 {
        self.version
    }

    /// Looks up a metadata value by key.
    pub fn get(&self, key: &str) -> Option<Value<'a>> {
        self.kv_index.get(key).map(|&i| self.kvs[i].1)
    }

    /// All metadata pairs in file order.
    pub fn kvs(&self) -> &[(&'a str, Value<'a>)] {
        &self.kvs
    }

    /// All tensor infos in file order.
    pub fn tensors(&self) -> &[TensorInfo<'a>] {
        &self.tensors
    }

    /// Looks up a tensor info by name.
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo<'a>> {
        self.tensor_index.get(name).map(|&i| &self.tensors[i])
    }

    /// Tensor-data alignment in bytes: `general.alignment`, or
    /// [`DEFAULT_ALIGNMENT`] when the key is absent.
    pub fn alignment(&self) -> u32 {
        self.alignment
    }

    /// Absolute byte offset where the tensor data blob starts.
    pub fn tensor_data_offset(&self) -> u64 {
        self.tensor_data_offset
    }

    fn named(&self, name: &str) -> Result<&TensorInfo<'a>> {
        self.tensor(name).ok_or_else(|| Error {
            offset: 0,
            kind: ErrorKind::UnknownTensor {
                name: name.to_owned(),
            },
        })
    }

    /// Bytes of the named tensor. Nothing is copied.
    ///
    /// Fails when the tensor is missing, and with [`ErrorKind::HeaderOnly`]
    /// for a value from [`GgufHeader::parsed`].
    pub fn tensor_bytes(&self, name: &str) -> Result<&'a [u8]> {
        let tensor = self.named(name)?;
        let file = self.file.ok_or_else(|| Error {
            offset: 0,
            kind: ErrorKind::HeaderOnly {
                name: name.to_owned(),
            },
        })?;
        // `parse` checked that this is inside the file.
        let start = self.tensor_data_offset.saturating_add(tensor.offset);
        slice_range(file, start, tensor.size).ok_or_else(|| Error {
            offset: start,
            kind: ErrorKind::TensorDataOutOfBounds {
                name: name.to_owned(),
            },
        })
    }

    /// Blocks of the named tensor.
    ///
    /// Fails like [`tensor_bytes`](Self::tensor_bytes), when the ggml type is
    /// not `B`, or when the byte length is not a multiple of the block size.
    pub fn tensor_blocks<B: kernels::Block>(&self, name: &str) -> Result<&'a [B]> {
        let bytes = self.tensor_bytes(name)?;
        view_blocks(name, self.named(name)?.ggml_type, bytes)
    }

    /// Bytes of `output.weight`, or of `token_embd.weight` when the file has
    /// no `output.weight`.
    ///
    /// The fallback is the tied-embedding case. The slice is the tensor's
    /// own bytes.
    pub fn output_weight(&self) -> Result<&'a [u8]> {
        let name = if self.tensor("output.weight").is_some() {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        self.tensor_bytes(name)
    }

    /// Tensor types in this file that Scribe cannot load yet.
    ///
    /// Each type is listed once, in the order the tensors appear.
    /// [`GgufFile::open`] returns [`ErrorKind::UnsupportedTensorTypes`] when
    /// this is non-empty. [`parse`](Self::parse) still accepts the file, so a
    /// caller can inspect a model Scribe cannot run.
    pub fn unsupported_types(&self) -> Vec<GgmlType> {
        let mut out = Vec::new();
        for tensor in &self.tensors {
            if !tensor.ggml_type.scribe_loads() && !out.contains(&tensor.ggml_type) {
                out.push(tensor.ggml_type);
            }
        }
        out
    }
}

fn view_blocks<'d, B: kernels::Block>(
    name: &str,
    actual: GgmlType,
    bytes: &'d [u8],
) -> Result<&'d [B]> {
    if actual.id() != B::ID {
        let Some(expected) = GgmlType::from_id(B::ID) else {
            return Err(Error {
                offset: 0,
                kind: ErrorKind::UnknownBlockId { id: B::ID },
            });
        };
        return Err(Error {
            offset: 0,
            kind: ErrorKind::TensorTypeMismatch {
                name: name.to_owned(),
                expected,
                actual,
            },
        });
    }
    kernels::cast_blocks(bytes).map_err(|err| Error {
        offset: 0,
        kind: ErrorKind::BlockLength {
            name: name.to_owned(),
            len: err.len as u64,
            block_size: err.block_size as u64,
        },
    })
}

fn slice_range(data: &[u8], start: u64, len: u64) -> Option<&[u8]> {
    let start = usize::try_from(start).ok()?;
    let len = usize::try_from(len).ok()?;
    let end = start.checked_add(len)?;
    data.get(start..end)
}
