//! The parser. It reads from a [`Source`], so the rules, their order and the
//! errors are the same for bytes in memory and for a file that is read piece
//! by piece. The result holds offsets, and [`Header::bind`] turns them into
//! views once all the bytes are there.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasher, RandomState};

use crate::limits::{At, Budget};
use crate::value::{Array, Value, ValueType};
use crate::{
    ALIGNMENT_KEY, DEFAULT_ALIGNMENT, Error, ErrorKind, GgmlType, Gguf, Limits, Result, TensorInfo,
};

const MAGIC: [u8; 4] = *b"GGUF";
/// llama.cpp's `GGUF_MAX_STRING_LENGTH`.
const MAX_STRING_LEN: u64 = 1 << 30;
/// llama.cpp's `GGUF_MAX_ARRAY_ELEMENTS`.
const MAX_ARRAY_LEN: u64 = 1 << 30;
/// ggml's `GGML_MAX_NAME`: names must be strictly shorter.
const MAX_NAME_LEN: usize = 64;
pub(crate) const MAX_DIMS: u32 = 4;
/// Smallest possible encoded KV pair: key length, a 1-byte key, type, 1-byte value.
const MIN_KV_BYTES: usize = 8 + 1 + 4 + 1;
/// Smallest possible tensor info: name length, n_dims, type, offset.
const MIN_TENSOR_INFO_BYTES: usize = 8 + 4 + 4 + 8;

/// Never reserve more than this many entries up front: counts are bounded by
/// the minimum encoding size, but decoded entries are larger than that.
const MAX_PREALLOC: usize = 1024;

/// The only way to preallocate a `Vec` from a count read out of a file.
#[expect(
    clippy::disallowed_methods,
    reason = "the one capped Vec::with_capacity"
)]
pub(crate) fn capped_vec<T>(n: usize) -> Vec<T> {
    Vec::with_capacity(n.min(MAX_PREALLOC))
}

/// The only way to preallocate a `HashSet` from a count read out of a file.
#[expect(
    clippy::disallowed_methods,
    reason = "the one capped HashSet::with_capacity"
)]
pub(crate) fn capped_set<T>(n: usize) -> HashSet<T> {
    HashSet::with_capacity(n.min(MAX_PREALLOC))
}

fn err_at(pos: usize, kind: ErrorKind) -> Error {
    Error {
        offset: pos as u64,
        kind,
    }
}

/// Bytes of a file, from the start on.
pub(crate) trait Source {
    /// The length of the whole file.
    fn file_len(&self) -> u64;

    /// Makes the first `end` bytes available. The caller has checked that the
    /// file is that long. If the file is valid, its header goes on for at
    /// least `more` bytes, so a source can read those too.
    fn fill(&mut self, end: usize, more: u64) -> Result<()>;

    /// The bytes that are available.
    fn bytes(&self) -> &[u8];
}

/// The bytes of a whole file.
impl Source for &[u8] {
    fn file_len(&self) -> u64 {
        self.len() as u64
    }

    fn fill(&mut self, _: usize, _: u64) -> Result<()> {
        Ok(())
    }

    fn bytes(&self) -> &[u8] {
        self
    }
}

/// A range of bytes in the header.
#[derive(Clone, Copy)]
struct Span {
    start: usize,
    end: usize,
}

impl Span {
    fn len(self) -> usize {
        self.end - self.start
    }

    fn of(self, bytes: &[u8]) -> &[u8] {
        &bytes[self.start..self.end]
    }

    /// The text of a span that the parser has already checked to be UTF-8.
    fn str(self, bytes: &[u8]) -> Result<&str> {
        std::str::from_utf8(self.of(bytes)).map_err(|e| {
            let field = "header";
            err_at(
                self.start + e.valid_up_to(),
                ErrorKind::InvalidUtf8 { field },
            )
        })
    }
}

/// A checked header. It borrows nothing: texts and arrays are ranges.
pub(crate) struct Header {
    version: u32,
    kvs: Vec<RawKv>,
    tensors: Vec<RawTensor>,
    alignment: u32,
    tensor_data_offset: u64,
}

struct RawKv {
    key: Span,
    value: RawValue,
}

enum RawValue {
    /// Anything but a string or an array.
    Plain(Value<'static>),
    String(Span),
    Array {
        elem: ValueType,
        len: u64,
        data: Span,
    },
}

struct RawTensor {
    name: Span,
    /// Where the offset field is, for errors.
    offset_at: usize,
    /// Complete except for the name.
    info: TensorInfo<'static>,
}

impl Header {
    /// Views of `bytes`, which are the ones that were parsed, or their first
    /// part if that has the whole header. `file` is the whole file, or `None`
    /// when only the header is there.
    pub fn bind<'a>(
        &self,
        bytes: &'a [u8],
        file: Option<&'a [u8]>,
        limits: Limits,
    ) -> Result<Gguf<'a>> {
        let at = |field| At { field, offset: 0 };

        let count = at("header.kv_count");
        let (mut kvs, mut kv_index) = (Vec::new(), HashMap::new());
        count.reserve(&mut kvs, self.kvs.len())?;
        kv_index
            .try_reserve(self.kvs.len())
            .map_err(|_| count.out_of_memory())?;
        for (i, kv) in self.kvs.iter().enumerate() {
            let key = kv.key.str(bytes)?;
            let value = match kv.value {
                RawValue::Plain(value) => value,
                RawValue::String(text) => Value::String(text.str(bytes)?),
                RawValue::Array { elem, len, data } => Value::Array(Array {
                    elem,
                    len,
                    bytes: data.of(bytes),
                }),
            };
            kv_index.insert(key, i);
            kvs.push((key, value));
        }

        let count = at("header.tensor_count");
        let (mut tensors, mut tensor_index) = (Vec::new(), HashMap::new());
        count.reserve(&mut tensors, self.tensors.len())?;
        tensor_index
            .try_reserve(self.tensors.len())
            .map_err(|_| count.out_of_memory())?;
        for (i, tensor) in self.tensors.iter().enumerate() {
            let name = tensor.name.str(bytes)?;
            tensor_index.insert(name, i);
            tensors.push(TensorInfo {
                name,
                ..tensor.info.clone()
            });
        }

        Ok(Gguf {
            version: self.version,
            kvs,
            kv_index,
            tensors,
            tensor_index,
            alignment: self.alignment,
            tensor_data_offset: self.tensor_data_offset,
            file,
            limits,
        })
    }
}

/// Checks the header at the start of `src`, and that all tensor data lies
/// inside the file.
pub(crate) fn parse(src: &mut impl Source, limits: Limits) -> Result<Header> {
    let parser = Parser {
        src,
        pos: 0,
        owed: 0,
        budget: Budget::new(limits),
        hasher: RandomState::new(),
    };
    parser.parse()
}

struct Parser<'s, S> {
    src: &'s mut S,
    pos: usize,
    /// How many bytes the header has at least after the item being read. Only
    /// a hint for the source.
    owed: u64,
    budget: Budget,
    hasher: RandomState,
}

impl<S: Source> Parser<'_, S> {
    fn err(&self, kind: ErrorKind) -> Error {
        err_at(self.pos, kind)
    }

    fn remaining(&self) -> u64 {
        self.src.file_len() - self.pos as u64
    }

    fn take(&mut self, n: u64, field: &'static str) -> Result<Span> {
        let available = self.remaining();
        if n > available {
            return Err(self.err(ErrorKind::Truncated {
                field,
                needed: n - available,
            }));
        }
        let start = self.pos;
        let end = start as u64 + n; // At most the length of the file.
        let at = At {
            field,
            offset: start as u64,
        };
        self.budget.header(end, at)?;
        let end = usize::try_from(end).map_err(|_| at.out_of_memory())?;
        self.src.fill(end, self.owed)?;
        self.pos = end;
        Ok(Span { start, end })
    }

    #[expect(clippy::expect_used, reason = "take returned exactly N bytes")]
    fn array<const N: usize>(&mut self, field: &'static str) -> Result<[u8; N]> {
        let bytes = self.take(N as u64, field)?.of(self.src.bytes());
        Ok(bytes.try_into().expect("take returned N bytes"))
    }

    fn u32(&mut self, field: &'static str) -> Result<u32> {
        self.array(field).map(u32::from_le_bytes)
    }

    fn u64(&mut self, field: &'static str) -> Result<u64> {
        self.array(field).map(u64::from_le_bytes)
    }

    /// Reads a length-prefixed UTF-8 string.
    fn string(&mut self, field: &'static str) -> Result<Span> {
        let start = self.pos;
        let len = self.u64(field)?;
        if len > MAX_STRING_LEN {
            return Err(err_at(start, ErrorKind::StringTooLong { field, len }));
        }
        // A string that the file cannot hold is the error of `take`.
        if len <= self.remaining() {
            let offset = start as u64;
            self.budget.string(len, At { field, offset })?;
        }
        let text = self.take(len, field)?;
        match std::str::from_utf8(text.of(self.src.bytes())) {
            Ok(_) => Ok(text),
            Err(e) => Err(err_at(
                text.start + e.valid_up_to(),
                ErrorKind::InvalidUtf8 { field },
            )),
        }
    }

    /// A key or name for an error, which [`Limits::max_quoted_len`] cuts.
    fn quote(&self, name: Span) -> String {
        let text = String::from_utf8_lossy(name.of(self.src.bytes()));
        self.budget.limits.quote(&text)
    }

    /// Fails if `name` contains a NUL byte. llama.cpp b11576 looks names up
    /// as C strings, so it would cut the name there.
    fn check_no_nul(&self, name: Span, field: &'static str) -> Result<()> {
        match name.of(self.src.bytes()).iter().position(|&b| b == 0) {
            Some(i) => Err(err_at(name.start + i, ErrorKind::ContainsNul { field })),
            None => Ok(()),
        }
    }

    /// Whether `name` is one of `earlier`. `seen` has their hashes, so that
    /// they are only searched when a hash comes up again.
    fn is_repeated(
        &self,
        name: Span,
        seen: &mut HashSet<u64>,
        mut earlier: impl Iterator<Item = Span>,
        at: At,
    ) -> Result<bool> {
        let bytes = self.src.bytes();
        let text = name.of(bytes);
        seen.try_reserve(1).map_err(|_| at.out_of_memory())?;
        let new = seen.insert(self.hasher.hash_one(text));
        Ok(!new && earlier.any(|other| other.of(bytes) == text))
    }

    /// Fails if `count` items of at least `min_bytes` each cannot fit in the
    /// remaining input. Called before every count-driven allocation.
    /// `at` is where the count itself was read.
    fn check_count(
        &self,
        count: u64,
        min_bytes: usize,
        field: &'static str,
        at: usize,
    ) -> Result<usize> {
        let max = self.remaining() / min_bytes as u64;
        usize::try_from(count)
            .ok()
            .filter(|_| count <= max)
            .ok_or_else(|| err_at(at, ErrorKind::CountTooLarge { field, count }))
    }

    fn parse(mut self) -> Result<Header> {
        let magic: [u8; 4] = self.array("header.magic")?;
        if magic != MAGIC {
            return Err(err_at(0, ErrorKind::BadMagic(magic)));
        }
        let version = self.u32("header.version")?;
        if version & 0xFFFF == 0 && version != 0 {
            return Err(err_at(self.pos - 4, ErrorKind::BigEndian));
        }
        if !(2..=3).contains(&version) {
            return Err(err_at(self.pos - 4, ErrorKind::UnsupportedVersion(version)));
        }
        let n_tensors = self.u64("header.tensor_count")?;
        let n_kv = self.u64("header.kv_count")?;

        let kvs = self.parse_kvs(n_kv, n_tensors.saturating_mul(MIN_TENSOR_INFO_BYTES as u64))?;
        let mut alignment = DEFAULT_ALIGNMENT;
        for kv in &kvs {
            if kv.key.of(self.src.bytes()) == ALIGNMENT_KEY.as_bytes() {
                let kind = match kv.value {
                    RawValue::Plain(Value::U32(a)) if a.is_power_of_two() => {
                        alignment = a;
                        continue;
                    }
                    RawValue::Plain(Value::U32(a)) => ErrorKind::BadAlignment(a),
                    _ => ErrorKind::AlignmentWrongType,
                };
                // The pair starts with the length of the key.
                return Err(err_at(kv.key.start - 8, kind));
            }
        }

        let tensors = self.parse_tensor_infos(n_tensors)?;

        // The blob starts at the next multiple of the alignment (only when
        // there are tensors, as in llama.cpp).
        let mut tensor_data_offset = self.pos as u64;
        if !tensors.is_empty() {
            let field = "data.padding";
            tensor_data_offset = tensor_data_offset.next_multiple_of(alignment.into());
            if tensor_data_offset > self.src.file_len() {
                return Err(self.err(ErrorKind::Truncated {
                    field,
                    needed: tensor_data_offset - self.src.file_len(),
                }));
            }
            let offset = self.pos as u64;
            self.budget
                .header(tensor_data_offset, At { field, offset })?;
        }

        self.check_tensor_layout(&tensors, alignment, tensor_data_offset)?;

        Ok(Header {
            version,
            kvs,
            tensors,
            alignment,
            tensor_data_offset,
        })
    }

    /// `owed` is the least that the tensor infos after the pairs take.
    fn parse_kvs(&mut self, n_kv: u64, owed: u64) -> Result<Vec<RawKv>> {
        let field = "header.kv_count";
        let n = self.check_count(n_kv, MIN_KV_BYTES, field, 16)?;
        let at = At { field, offset: 16 };
        self.budget.kvs(n_kv, at)?;
        let mut kvs: Vec<RawKv> = capped_vec(n);
        let mut seen = capped_set(n);
        for i in 0..n {
            let owed = owed.saturating_add(((n - 1 - i) * MIN_KV_BYTES) as u64);
            self.owed = owed;
            let key = self.string("kv.key")?;
            let key_pos = key.start - 8;
            if key.len() == 0 {
                return Err(err_at(key_pos, ErrorKind::EmptyKey));
            }
            self.check_no_nul(key, "kv.key")?;
            if self.is_repeated(key, &mut seen, kvs.iter().map(|kv| kv.key), at)? {
                return Err(err_at(key_pos, ErrorKind::DuplicateKey(self.quote(key))));
            }
            let ty = self.value_type(key)?;
            let value = self.value(key, ty, owed)?;
            at.push(&mut kvs, RawKv { key, value })?;
        }
        Ok(kvs)
    }

    fn value_type(&mut self, key: Span) -> Result<ValueType> {
        let id = self.u32("kv.type")?;
        ValueType::from_id(id).ok_or_else(|| {
            err_at(
                self.pos - 4,
                ErrorKind::InvalidValueType {
                    key: self.quote(key),
                    type_id: id,
                },
            )
        })
    }

    fn value(&mut self, key: Span, ty: ValueType, owed: u64) -> Result<RawValue> {
        use ValueType as T;
        let field = "kv.value";
        Ok(RawValue::Plain(match ty {
            T::U8 => Value::U8(u8::from_le_bytes(self.array(field)?)),
            T::I8 => Value::I8(i8::from_le_bytes(self.array(field)?)),
            T::U16 => Value::U16(u16::from_le_bytes(self.array(field)?)),
            T::I16 => Value::I16(i16::from_le_bytes(self.array(field)?)),
            T::U32 => Value::U32(u32::from_le_bytes(self.array(field)?)),
            T::I32 => Value::I32(i32::from_le_bytes(self.array(field)?)),
            T::F32 => Value::F32(f32::from_le_bytes(self.array(field)?)),
            T::U64 => Value::U64(u64::from_le_bytes(self.array(field)?)),
            T::I64 => Value::I64(i64::from_le_bytes(self.array(field)?)),
            T::F64 => Value::F64(f64::from_le_bytes(self.array(field)?)),
            T::Bool => {
                let byte = self.take(1, field)?;
                self.check_bools(key, byte)?;
                Value::Bool(byte.of(self.src.bytes()) == [1])
            }
            T::String => return Ok(RawValue::String(self.string(field)?)),
            T::Array => return self.array_value(key, owed),
        }))
    }

    fn check_bools(&self, key: Span, bools: Span) -> Result<()> {
        let bytes = bools.of(self.src.bytes());
        match bytes.iter().position(|&b| b > 1) {
            Some(i) => Err(err_at(
                bools.start + i,
                ErrorKind::InvalidBool {
                    key: self.quote(key),
                    byte: bytes[i],
                },
            )),
            None => Ok(()),
        }
    }

    fn array_value(&mut self, key: Span, owed: u64) -> Result<RawValue> {
        let elem = self.value_type(key)?;
        if elem == ValueType::Array {
            return Err(err_at(
                self.pos - 4,
                ErrorKind::NestedArray {
                    key: self.quote(key),
                },
            ));
        }
        let len = self.u64("kv.array_len")?;
        let len_pos = self.pos - 8;
        if len > MAX_ARRAY_LEN {
            return Err(err_at(
                len_pos,
                ErrorKind::ArrayTooLong {
                    key: self.quote(key),
                    len,
                },
            ));
        }
        let start = self.pos;
        match elem.fixed_size() {
            Some(width) => {
                // len <= 2^30 and width <= 8, so this cannot overflow.
                let data = self.take(len * width as u64, "kv.array_data")?;
                if elem == ValueType::Bool {
                    self.check_bools(key, data)?;
                }
            }
            None => {
                // Every string needs at least its 8-byte length prefix.
                let field = "kv.array_len";
                self.check_count(len, 8, field, len_pos)?;
                let offset = len_pos as u64;
                self.budget.work(len, At { field, offset })?;
                for i in 0..len {
                    self.owed = owed.saturating_add((len - 1 - i) * 8);
                    self.string("kv.array_string")?;
                }
            }
        }
        let end = self.pos;
        let data = Span { start, end };
        Ok(RawValue::Array { elem, len, data })
    }

    fn parse_tensor_infos(&mut self, n_tensors: u64) -> Result<Vec<RawTensor>> {
        let field = "header.tensor_count";
        let n = self.check_count(n_tensors, MIN_TENSOR_INFO_BYTES, field, 8)?;
        let at = At { field, offset: 8 };
        self.budget.tensors(n_tensors, at)?;
        let mut tensors: Vec<RawTensor> = capped_vec(n);
        let mut seen = capped_set(n);
        for i in 0..n {
            self.owed = ((n - 1 - i) * MIN_TENSOR_INFO_BYTES) as u64;
            let name = self.string("tensor.name")?;
            let name_pos = name.start - 8;
            self.check_no_nul(name, "tensor.name")?;
            if name.len() >= MAX_NAME_LEN {
                return Err(err_at(
                    name_pos,
                    ErrorKind::TensorNameTooLong {
                        name: self.quote(name),
                        len: name.len() as u64,
                    },
                ));
            }
            if self.is_repeated(name, &mut seen, tensors.iter().map(|t| t.name), at)? {
                return Err(err_at(
                    name_pos,
                    ErrorKind::DuplicateTensorName(self.quote(name)),
                ));
            }

            let n_dims = self.u32("tensor.n_dims")?;
            if n_dims > MAX_DIMS {
                return Err(err_at(
                    self.pos - 4,
                    ErrorKind::TooManyDims {
                        name: self.quote(name),
                        n_dims,
                    },
                ));
            }
            let mut ne = [1u64; MAX_DIMS as usize];
            for d in ne.iter_mut().take(n_dims as usize) {
                *d = self.u64("tensor.dims")?;
                if *d > i64::MAX as u64 {
                    return Err(err_at(
                        self.pos - 8,
                        ErrorKind::DimOutOfRange {
                            name: self.quote(name),
                            dim: *d,
                        },
                    ));
                }
            }
            let shape_overflow = |parser: &Self| {
                let name = parser.quote(name);
                parser.err(ErrorKind::ShapeOverflow { name })
            };
            let n_elements = ne
                .iter()
                .try_fold(1u64, |acc, &d| acc.checked_mul(d))
                .filter(|&n| n <= i64::MAX as u64)
                .ok_or_else(|| shape_overflow(self))?;

            let type_id = self.u32("tensor.type")?;
            let ggml_type = GgmlType::from_id(type_id).ok_or_else(|| {
                err_at(
                    self.pos - 4,
                    ErrorKind::UnknownGgmlType {
                        name: self.quote(name),
                        type_id,
                    },
                )
            })?;
            let block_size = ggml_type.block_size();
            if ne[0] % block_size != 0 {
                return Err(err_at(
                    self.pos - 4,
                    ErrorKind::RowNotBlockAligned {
                        name: self.quote(name),
                        ne0: ne[0],
                        block_size,
                    },
                ));
            }
            let size = (n_elements / block_size)
                .checked_mul(ggml_type.type_size())
                .ok_or_else(|| shape_overflow(self))?;

            let offset_at = self.pos;
            let offset = self.u64("tensor.offset")?;
            let info = TensorInfo {
                name: "",
                n_dims,
                ne,
                ggml_type,
                offset,
                size,
            };
            let tensor = RawTensor {
                name,
                offset_at,
                info,
            };
            at.push(&mut tensors, tensor)?;
        }
        Ok(tensors)
    }

    /// Checks that tensors are packed in info order, each starting at the
    /// previous end rounded up to the alignment, and that all data is in bounds.
    fn check_tensor_layout(
        &self,
        tensors: &[RawTensor],
        alignment: u32,
        data_offset: u64,
    ) -> Result<()> {
        let file_len = self.src.file_len();
        let mut expected = 0u64;
        for t in tensors {
            let (offset, size) = (t.info.offset, t.info.size);
            if offset != expected {
                return Err(err_at(
                    t.offset_at,
                    ErrorKind::TensorOffsetMismatch {
                        name: self.quote(t.name),
                        offset,
                        expected,
                    },
                ));
            }
            let end = data_offset
                .checked_add(offset)
                .and_then(|start| start.checked_add(size));
            if end.is_none_or(|end| end > file_len) {
                return Err(err_at(
                    t.offset_at,
                    ErrorKind::TensorDataOutOfBounds {
                        name: self.quote(t.name),
                    },
                ));
            }
            expected = size
                .checked_next_multiple_of(alignment.into())
                .and_then(|padded| expected.checked_add(padded))
                .ok_or_else(|| {
                    err_at(
                        t.offset_at,
                        ErrorKind::ShapeOverflow {
                            name: self.quote(t.name),
                        },
                    )
                })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::limits::{KV_BYTES, TENSOR_BYTES};

    #[test]
    fn preallocation_is_capped() {
        const COUNT: usize = 1 << 20;
        let vec = capped_vec::<u8>(COUNT).capacity();
        assert!(vec < COUNT, "capped_vec reserved {vec} entries");
        let set = capped_set::<u8>(COUNT).capacity();
        assert!(set < COUNT, "capped_set reserved {set} entries");
    }

    /// `Limits::max_decoded_len` counts fixed sizes. They cover the entries
    /// of every collection with one entry per pair or tensor, and what those
    /// can take on top: a `Vec` that grows by doubling has up to twice the
    /// entries, and a hash table up to 16/7 of them plus a byte for each.
    #[test]
    fn the_decoded_sizes_cover_the_collections() {
        let table = |entry: usize| (entry + 1) * 16 / 7 + 1;
        let index = table(size_of::<(&str, usize)>());
        let seen = table(size_of::<u64>());

        let kv = 2 * size_of::<RawKv>() + size_of::<(&str, Value)>() + index + seen;
        assert!(kv as u64 <= KV_BYTES, "a pair takes {kv} bytes");

        // `GgufFile` has a table too, with a copy of the name.
        let file = crate::mmap::TABLE_ENTRY_BYTES;
        let tensor = 2 * size_of::<RawTensor>()
            + size_of::<TensorInfo>()
            + index
            + seen
            + table(file)
            + MAX_NAME_LEN;
        assert!(
            tensor as u64 <= TENSOR_BYTES,
            "a tensor takes {tensor} bytes"
        );
    }
}
