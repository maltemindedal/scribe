# GGUF parser reference

The `gguf` crate parses a GGUF header from a byte slice and, through
[`GgufFile::open`](#opening-a-file), from a read-only private mapping of a
file. Tensor views borrow those bytes. Nothing is copied and nothing is
dequantised. Source: [`crates/gguf/src/`](../../crates/gguf/src/). Block
layouts live in [`kernels`](../../crates/kernels/src/block.rs).

For the API with full signatures, run `cargo doc -p gguf --open`.

## Entry point

```rust
use gguf::{Gguf, GgufFile};
use kernels::BlockQ8_0;

// Nothing may truncate or write the file while the mapping is alive.
// The result of truncation depends on the platform. SIGBUS on a later access,
// which kills the process, is one possible result. A write is undefined
// behaviour for the slices this returns.
let file = GgufFile::open("models/Qwen3-0.6B-Q8_0.gguf")?;
let model = Gguf::parse(file.bytes())?;
assert_eq!(
    model.get("general.architecture").unwrap().as_str(),
    Some("qwen3")
);
let q = file.tensor_blocks::<BlockQ8_0>("blk.0.attn_q.weight")?;
println!("{} Q8_0 blocks", q.len());
```

`Gguf::parse` remains the entry point for a buffer the caller already holds.
`Gguf<'a>` borrows from that buffer. Keys, string values, and arrays are
views, not copies.

## Opening a file

`GgufFile::open` maps the file with `PROT_READ` and `MAP_PRIVATE`, parses the
header once, and keeps a table of each tensor's name, ggml type, and byte
range. Later tensor lookups use that table. `open` rejects the file when any
tensor type is not one Scribe can load. The error lists every such type, in
tensor order, once each. `Gguf::parse` does not apply that check.

| Method | Returns |
|---|---|
| `open(path)` | `Result<GgufFile>`. Same as `open_with` with `MapOptions::default`. |
| `open_with(path, MapOptions)` | `Result<GgufFile>`. `MapOptions.populate` requests `MAP_POPULATE` and prefaults the whole file. Which targets honour it is in [`Mapped::open`](../../crates/mapfile/src/lib.rs). |
| `bytes()` | `&[u8]` of the whole mapping. `Gguf::parse` of this slice borrows the file. |
| `parsed()` | `Result<Gguf>` borrowing the mapping. Walks the header on every call. Tensor methods do not call it. |
| `tensor_bytes(name)` | `Result<&[u8]>`. The slice is that tensor, from the table built at `open`, and it points into the mapping. |
| `tensor_blocks::<B>(name)` | `Result<&[B]>` when the tensor's ggml type id is `B::ID`. |
| `output_weight()` | `Result<&[u8]>`. Bytes of `output.weight`, or of `token_embd.weight` when `output.weight` is absent. Same address as that tensor. |
| `advise_willneed()` | `Result<()>`. `madvise(MADV_WILLNEED)` over the whole mapping. This asks the kernel to read the file in. |
| `advise_populate_read()` | `Result<()>`. `madvise(MADV_POPULATE_READ)`, which prefaults every page. Which targets honour it is in [`Mapped::advise_populate_read`](../../crates/mapfile/src/lib.rs). |
| `advise_hugepage()` | `madvise(MADV_HUGEPAGE)`. A kernel that rejects the advice is ignored. Which targets honour it is in [`Mapped::advise_hugepage`](../../crates/mapfile/src/lib.rs). Returns `()`. |
| `lock()` | `Result<()>`. `mlock` of the whole mapping. Fails when the lock limit is too low. |

`GgufFile` needs a Unix target. The mapping is a `mapfile::Mapped`, and
`memmap2` 0.9.11 provides `Advice`, `advise`, and `lock` only under
`cfg(unix)`, so `mapfile` and `gguf` don't compile for Windows.

`open` does not call the advise or lock helpers. `MapOptions::default` does
not populate.

### Inspecting a header

`GgufHeader` is for looking at a file, not for loading it. It accepts every
known tensor type, so it can describe a file that `GgufFile::open` rejects.
It has no access to the mapped bytes or to tensor data. `scribe info` uses it.

| Method | Returns |
|---|---|
| `GgufHeader::open(path)` | `Result<GgufHeader>`. Maps the file without prefaulting it, under the [file contract](#file-contract). It does not check the contents. |
| `parsed()` | `Result<Gguf>` borrowing the mapping. Checks the whole header, and that the tensor data lies inside the file, on every call. |

### File contract

`open` and `open_with` are safe functions with a contract the compiler cannot
check. Nothing may truncate or write the file for the life of the `GgufFile`.
The result of truncation depends on the platform. `SIGBUS` on a later access,
which kills the process, is one possible result, so do not rely on a crash to
reveal a truncated file. A write, from this process or another, is undefined
behaviour for the slices `open` returns. `MAP_PRIVATE` does not take a private
copy of a read-only file. To replace a model, write a new file and rename it
over the old one.

The functions are not `unsafe fn` because no code at a call site can check or
discharge that obligation. The one `unsafe` block is in `mapfile`, and `gguf`
has `#![forbid(unsafe_code)]`. See
[ADR 0004](../architecture/decisions/0004-mapfile-and-safe-open.md).

Scribe loads these tensor types:

| Kind | Types |
|---|---|
| Plain bytes, no block struct | `f32`, `f16`, `f64`, `bf16`, `i8`, `i16`, `i32`, `i64` |
| Blocks in `kernels` | `q4_0`, `q4_1`, `q5_0`, `q5_1`, `q8_0`, `q2_K`, `q3_K`, `q4_K`, `q5_K`, `q6_K`, `q8_K` |

Every other known ggml type parses, and `open` rejects the file. That
includes `q8_1`, the `iq` types, `tq1_0`, `tq2_0`, `mxfp4`, `nvfp4`, `q1_0`,
and `q2_0`.

## Types

### `Gguf<'a>`

| Method | Returns |
|---|---|
| `Gguf::parse(data: &[u8])` | `Result<Gguf>`. Parses and validates the whole header and checks every tensor's data lies inside `data`. |
| `version()` | GGUF version, `2` or `3`. |
| `get(key)` | `Option<Value>` for a metadata key. |
| `kvs()` | All metadata pairs, in file order. |
| `tensors()` | All `TensorInfo` entries, in file order. |
| `tensor(name)` | `Option<&TensorInfo>` by name. |
| `alignment()` | Tensor-data alignment: `general.alignment`, or 32 when absent. |
| `tensor_data_offset()` | Absolute byte offset where the tensor data blob starts. |
| `tensor_bytes(data, name)` | `Result<&[u8]>` for that tensor inside `data`. `data` is the slice passed to `parse`. |
| `tensor_blocks::<B>(data, name)` | `Result<&[B]>` when the tensor's ggml type id is `B::ID`. |
| `output_weight(data)` | `Result<&[u8]>`. `output.weight`, or `token_embd.weight` when `output.weight` is absent. |
| `unsupported_types()` | Tensor types Scribe cannot load, once each, in tensor order. |

The crate also exports `DEFAULT_ALIGNMENT` (`32`) and `ALIGNMENT_KEY`
(`"general.alignment"`).

### `TensorInfo<'a>`

| Member | Meaning |
|---|---|
| `name` | Tensor name. |
| `ggml_type` | Element type, a `GgmlType`. |
| `offset` | Byte offset of the data, relative to `tensor_data_offset()`. |
| `size` | Size of the data in bytes. |
| `dims()` | Dimensions in ggml order: `dims()[0]` is the contiguous dimension, so a PyTorch `[out, in]` weight appears as `[in, out]`. |
| `n_elements()` | Product of the dimensions. |

### `Value<'a>`

One variant per GGUF value type: `U8`, `I8`, `U16`, `I16`, `U32`, `I32`,
`U64`, `I64`, `F32`, `F64`, `Bool`, `String(&str)` and `Array(Array)`.

| Accessor | Returns `Some` for |
|---|---|
| `as_str()` | `String` |
| `as_array()` | `Array` |
| `as_u64()` | Unsigned integers and non-negative signed integers |
| `as_f32()` | `F32` |
| `as_bool()` | `Bool` |

`ValueType::name()` is the spelling used in a header card, such as `"u8"` or `"array"`.

### `Array<'a>`

Arrays are stored as element type, length and a byte range, so a 151,936-entry
vocabulary is not decoded at load time.

| Method | Returns |
|---|---|
| `elem_type()` | The element `ValueType`. |
| `len()`, `is_empty()` | Element count. |
| `bytes()` | The raw encoded bytes. |
| `strings()` | Iterator over `&str`, for string arrays. |
| `bools()` | Iterator over `bool`, for bool arrays. |
| `u8s()`, `i8s()`, `u16s()`, `i16s()`, `u32s()`, `i32s()`, `u64s()`, `i64s()`, `f32s()`, `f64s()` | Typed iterator when the element type matches, otherwise `None`. |

### `GgmlType`

The tensor element types, with ids and sizes copied from ggml rather than from
the GGUF spec. `id()`, `name()`, `block_size()` (elements per block) and
`type_size()` (bytes per block) expose the table. Unknown or removed ids are
rejected at parse time.

| Ids | Types |
|---|---|
| 0, 1, 28, 30 | `f32`, `f16`, `f64`, `bf16` |
| 2, 3, 6, 7, 8, 9 | `q4_0`, `q4_1`, `q5_0`, `q5_1`, `q8_0`, `q8_1` |
| 10 to 15 | `q2_K`, `q3_K`, `q4_K`, `q5_K`, `q6_K`, `q8_K` |
| 16 to 23, 29 | `iq2_xxs`, `iq2_xs`, `iq3_xxs`, `iq1_s`, `iq4_nl`, `iq3_s`, `iq2_s`, `iq4_xs`, `iq1_m` |
| 24 to 27 | `i8`, `i16`, `i32`, `i64` |
| 34, 35 | `tq1_0`, `tq2_0` |
| 39 to 42 | `mxfp4`, `nvfp4`, `q1_0`, `q2_0` |

_As of 2026-10; source of truth: the `TABLE` in
[`crates/gguf/src/ggml_type.rs`](../../crates/gguf/src/ggml_type.rs), which
follows llama.cpp's `ggml.h` and `ggml-common.h`._

The loadable quantized types have a matching struct in `kernels`. Each struct
is `repr(C)`, alignment 1, and made of `u8` and `i8` arrays. An f16 scale is
`[u8; 2]`. Q8_K stores its f32 scale as `[u8; 4]` and its sixteen i16 sums as
`[[u8; 2]; 16]`, which keeps the block at 292 bytes and alignment 1. The C
layout of Q8_K is alignment 4. `cast_blocks` returns an error when the byte
length is not a multiple of the block size. A `gguf` test checks each block's
id and size against this table.

## Header card

`gguf::card::to_json(&model)` returns pretty JSON for a parsed header.
`gguf::card::json_from_witness(bytes)` reads an `SWR1` witness and returns
that same JSON, or `card::WitnessError`. The error's `Display` text starts
with `invalid witness:`. Both functions call one writer. This is not
`scribe info`. The `scribe` binary does not print a card.

`gguf-card`, a binary in this crate, is the development tool. `dump <file>`
reads the file and prints `to_json`. `accept` reads a witness on stdin and
prints `json_from_witness`. `header <file>` writes the bytes before the
tensor blob. `tools/gguf_dump.py` builds the witness with the `gguf` Python
package at version 0.19.0 and pipes it to `gguf-card accept`.

The JSON is two-space indented, with one space after `:`, one field per
line, and one trailing newline. An empty array is `[]` on that line. A
non-empty array puts one element on each line. Non-ASCII text is raw UTF-8.
The escapes are `\"`, `\\`, `\n`, `\r`, `\t`, and `\u00` plus two lowercase
hex digits for every other code unit below `0x20`. `/` is not escaped.

Top-level field order is `version`, `alignment`, `tensor_data_offset`,
`metadata`, `tensors`. `version` and `alignment` are unquoted `u32`
decimals. `tensor_data_offset`, each tensor `offset`, each dimension, each
array `len`, each `u64` scalar, and each `i64` scalar are quoted decimal
strings. A negative `i64` keeps the leading `-` inside the quotes. Integer
scalars from `u8` through `i32` are unquoted decimals. An `f32` value is a
quoted 8-digit lowercase hex string of its bits. An `f64` value is 16
digits. Bools are `true` or `false`.

Metadata and tensors stay in file order. A scalar metadata item has `key`,
`type`, `value`. An array item has `key`, `type` (`"array"`), `elem`,
`len`, `head`, `digest`. There is no nested `value` object. `len` is the
full element count. `head` keeps at most four elements. `digest` is 16
lowercase hex digits of FNV-1a 64 over every element, in file order.
Fixed-width elements contribute their little-endian bytes. A string
contributes its `u64` byte length, then the UTF-8 bytes. Nested arrays are
rejected.
Tensor field order is `name`, `dims`, `type`, `offset`. `dims` are in ggml
order, so `dims()[0]` is the contiguous dimension. `type` is
`GgmlType::name()`, such as `q8_0`. Value-type names come from
`ValueType::name()`.

The witness is little-endian, with magic `SWR1` and no padding. Lengths are
`u64`. Type ids are GGUF value-type ids. A bool byte must be 0 or 1. An
array records its element type, its length, how many elements follow,
every element, and then the FNV-1a 64 digest as a `u64`. The reader checks
the remaining length before it
allocates, keeps at most four array elements, and returns `WitnessError` on
a short buffer. `alignment` must fit in a `u32`.

## Validation rules

The parser treats its input as hostile. Its rules follow `gguf.cpp` in
llama.cpp b11576, the build pinned in
[`tools/llama.cpp/PIN`](../../tools/llama.cpp/PIN):

- Magic must be `GGUF`. Versions 2 and 3 are accepted. A big-endian file is
  detected and rejected.
- Every count is checked against the remaining bytes before anything is
  allocated, and all offset and size arithmetic is checked.
- Strings are at most 1 GiB and arrays at most 2^30 elements.
- Metadata keys are non-empty and unique. Arrays cannot nest.
- `general.alignment`, when present, must be a `u32` power of two.
- Tensor names are unique and shorter than 64 bytes.
- Metadata keys and tensor names contain no NUL byte. String values may.
- Tensors have at most 4 dimensions, each at most `i64::MAX`, and the element
  count must not overflow.
- `dims()[0]` must be a multiple of the type's block size.
- Tensor data is packed in info order: each tensor starts at the previous
  tensor's end rounded up to the alignment, with no gaps, and lies inside the
  input.

Four rules are stricter than in that build: strings must be valid UTF-8,
keys and tensor names must not contain a NUL byte, bools must be `0` or `1`,
and all tensor data must lie inside the input, which `gguf.cpp` checks only
when its caller also loads the data. llama.cpp added the NUL rule after
b11576, in
[22d68b8](https://github.com/ggml-org/llama.cpp/commit/22d68b8ac3be9f81121b52268de6a8d094dacc07).

Each rule above has a test in
[`crates/gguf/tests/strictness.rs`](../../crates/gguf/tests/strictness.rs).

Two rules are less strict than in b11576:

- The input may end right after the last tensor's data. `gguf.cpp` rejects
  such a file when its caller also loads the data, because it reads the
  padding after the last tensor too.
- A shape may have a zero dimension after a running product that exceeds
  `i64::MAX` but fits in a `u64`, such as `[2^62, 2, 0]`. `gguf.cpp` rejects
  that product. Scribe checks the final element count, which is 0.

## Errors

`Gguf::parse` returns `gguf::Error`, which carries the byte `offset` where the
problem was found and an `ErrorKind`. Its `Display` output starts with
`invalid GGUF at byte <offset>:`. `ErrorKind` is `#[non_exhaustive]`.

| `ErrorKind` | Raised when |
|---|---|
| `Truncated { field, needed }` | The input ends while reading `field`. |
| `BadMagic` | The first four bytes are not `GGUF`. |
| `BigEndian` | The version looks byte-swapped. |
| `UnsupportedVersion` | The version is not 2 or 3. |
| `CountTooLarge { field, count }` | A count cannot fit in the remaining bytes. |
| `StringTooLong`, `ArrayTooLong` | A string or array exceeds the cap. |
| `InvalidUtf8 { field }` | A string is not valid UTF-8. |
| `ContainsNul { field }` | A metadata key or tensor name contains a NUL byte. `offset` is that byte. |
| `EmptyKey`, `DuplicateKey` | A metadata key is empty or repeated. |
| `InvalidValueType`, `NestedArray`, `InvalidBool` | A metadata value is malformed. |
| `AlignmentWrongType`, `BadAlignment` | `general.alignment` is not a `u32` power of two. |
| `TensorNameTooLong`, `DuplicateTensorName` | A tensor name is too long or repeated. |
| `TooManyDims`, `DimOutOfRange`, `ShapeOverflow` | A tensor shape is invalid. |
| `UnknownGgmlType` | A tensor type id is not in the table. |
| `RowNotBlockAligned` | `dims()[0]` is not a whole number of blocks. |
| `TensorOffsetMismatch` | A tensor does not start where the packed layout expects. |
| `TensorDataOutOfBounds` | A tensor's data runs past the end of the input. |
| `UnknownTensor` | No tensor has that name. `offset` is 0. |
| `TensorTypeMismatch` | `tensor_blocks` was asked for a different ggml type than the tensor's. `offset` is 0. |
| `BlockLength` | The tensor's byte length is not a multiple of the block size. `offset` is 0. |
| `UnsupportedTensorTypes` | `GgufFile::open` found one or more tensor types Scribe cannot load. The list is complete. `offset` is 0. |
| `Io` | Opening, mapping, advising, or locking the file failed. The message names the operation and includes the OS error. It has no `invalid GGUF` prefix. |
| `UnknownBlockId` | `Block::ID` is not a ggml type id. `offset` is 0. |

Field names in errors are dotted paths such as `kv.key` or `tensor.dims`.
