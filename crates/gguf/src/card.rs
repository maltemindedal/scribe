use std::fmt;

use crate::limits::{At, Budget};
use crate::{Array, Error, GgmlType, Gguf, Limits, Result, Value, ValueType};

const HEAD: usize = 4;
const WITNESS_MAGIC: &[u8; 4] = b"SWR1";
const MIN_META_RECORD: usize = 8 + 4 + 1;
const MIN_TENSOR_RECORD: usize = 8 + 8 + 4 + 8;

/// JSON header card for `model`.
///
/// The text is not the `scribe info` command. It fails when it would be longer
/// than the [`Limits::max_card_len`] that `model` was parsed with.
pub fn to_json(model: &Gguf<'_>) -> Result<String> {
    write_json(&project(parts_from_gguf(model)?), &model.limits)
}

/// JSON header card for an `SWR1` witness.
///
/// The same writer as [`to_json`]. A short or malformed buffer is an error.
/// The default [`Limits`] apply, as they do to a header.
pub fn json_from_witness(bytes: &[u8]) -> std::result::Result<String, WitnessError> {
    json_from_witness_with(bytes, Limits::default())
}

/// [`json_from_witness`] with other [`Limits`].
pub fn json_from_witness_with(
    bytes: &[u8],
    limits: Limits,
) -> std::result::Result<String, WitnessError> {
    let card = project(parts_from_witness(bytes, limits)?);
    Ok(write_json(&card, &limits)?)
}

/// A witness blob [`json_from_witness`] rejected.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum WitnessError {
    /// The blob is not a valid witness.
    Invalid { reason: &'static str },
    /// The witness or its card goes over a limit, or there is no memory for
    /// it. The offset in the error is one in the witness, and 0 for the card.
    Limit(Error),
}

impl WitnessError {
    fn new(reason: &'static str) -> Self {
        Self::Invalid { reason }
    }
}

impl From<Error> for WitnessError {
    fn from(err: Error) -> Self {
        Self::Limit(err)
    }
}

impl fmt::Display for WitnessError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid { reason } => write!(f, "invalid witness: {reason}"),
            Self::Limit(err) => err.fmt(f),
        }
    }
}

impl std::error::Error for WitnessError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ScalarKind {
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    U64,
    I64,
    F32,
    F64,
    Bool,
    String,
}

/// Texts are borrowed from the header or the witness.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Scalar<'a> {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32Bits(u32),
    F64Bits(u64),
    Bool(bool),
    String(&'a str),
}

#[derive(Clone, Debug)]
enum MetaBody<'a> {
    Scalar(Scalar<'a>),
    Array {
        elem: ScalarKind,
        len: u64,
        head: Vec<Scalar<'a>>,
        digest: u64,
    },
}

#[derive(Clone, Debug)]
struct Meta<'a> {
    key: &'a str,
    body: MetaBody<'a>,
}

#[derive(Clone, Debug)]
struct TensorCard<'a> {
    name: &'a str,
    dims: Vec<u64>,
    ggml_type: GgmlType,
    offset: u64,
}

#[derive(Clone, Debug)]
struct Card<'a> {
    version: u32,
    alignment: u32,
    tensor_data_offset: u64,
    metadata: Vec<Meta<'a>>,
    tensors: Vec<TensorCard<'a>>,
}

fn head_len(len: u64) -> usize {
    usize::try_from(len).unwrap_or(HEAD).min(HEAD)
}

fn project(mut card: Card<'_>) -> Card<'_> {
    for meta in &mut card.metadata {
        if let MetaBody::Array {
            elem, len, head, ..
        } = &mut meta.body
        {
            let keep = head_len(*len);
            head.truncate(keep);
            assert_eq!(head.len(), keep, "array head shorter than the card allows");
            assert!(
                head.iter().all(|scalar| scalar_kind(scalar) == *elem),
                "array head element kind"
            );
        }
    }
    assert!(card.tensors.iter().all(|tensor| tensor.dims.len() <= 4));
    card
}

fn parts_from_gguf<'a>(model: &Gguf<'a>) -> Result<Card<'a>> {
    let at = At {
        field: "card",
        offset: 0,
    };
    let mut metadata = Vec::new();
    for &(key, value) in model.kvs() {
        let body = meta_body(value);
        at.push(&mut metadata, Meta { key, body })?;
    }
    let mut tensors = Vec::new();
    for tensor in model.tensors() {
        let tensor = TensorCard {
            name: tensor.name,
            dims: tensor.dims().to_vec(),
            ggml_type: tensor.ggml_type,
            offset: tensor.offset,
        };
        at.push(&mut tensors, tensor)?;
    }
    Ok(Card {
        version: model.version(),
        alignment: model.alignment(),
        tensor_data_offset: model.tensor_data_offset(),
        metadata,
        tensors,
    })
}

fn meta_body(value: Value<'_>) -> MetaBody<'_> {
    MetaBody::Scalar(match value {
        Value::U8(v) => Scalar::U8(v),
        Value::I8(v) => Scalar::I8(v),
        Value::U16(v) => Scalar::U16(v),
        Value::I16(v) => Scalar::I16(v),
        Value::U32(v) => Scalar::U32(v),
        Value::I32(v) => Scalar::I32(v),
        Value::U64(v) => Scalar::U64(v),
        Value::I64(v) => Scalar::I64(v),
        Value::F32(v) => Scalar::F32Bits(v.to_bits()),
        Value::F64(v) => Scalar::F64Bits(v.to_bits()),
        Value::Bool(v) => Scalar::Bool(v),
        Value::String(v) => Scalar::String(v),
        Value::Array(array) => {
            return MetaBody::Array {
                elem: kind_of(array.elem_type()),
                len: array.len(),
                head: array_head(array),
                digest: array_digest(array),
            };
        }
    })
}

#[expect(
    clippy::unwrap_used,
    reason = "each arm matches elem_type, so its typed accessor is Some"
)]
fn array_head(array: Array<'_>) -> Vec<Scalar<'_>> {
    let n = head_len(array.len());
    match array.elem_type() {
        ValueType::U8 => array.u8s().unwrap().take(n).map(Scalar::U8).collect(),
        ValueType::I8 => array.i8s().unwrap().take(n).map(Scalar::I8).collect(),
        ValueType::U16 => array.u16s().unwrap().take(n).map(Scalar::U16).collect(),
        ValueType::I16 => array.i16s().unwrap().take(n).map(Scalar::I16).collect(),
        ValueType::U32 => array.u32s().unwrap().take(n).map(Scalar::U32).collect(),
        ValueType::I32 => array.i32s().unwrap().take(n).map(Scalar::I32).collect(),
        ValueType::U64 => array.u64s().unwrap().take(n).map(Scalar::U64).collect(),
        ValueType::I64 => array.i64s().unwrap().take(n).map(Scalar::I64).collect(),
        ValueType::F32 => array
            .f32s()
            .unwrap()
            .take(n)
            .map(|v| Scalar::F32Bits(v.to_bits()))
            .collect(),
        ValueType::F64 => array
            .f64s()
            .unwrap()
            .take(n)
            .map(|v| Scalar::F64Bits(v.to_bits()))
            .collect(),
        ValueType::Bool => array.bools().unwrap().take(n).map(Scalar::Bool).collect(),
        ValueType::String => array
            .strings()
            .unwrap()
            .take(n)
            .map(Scalar::String)
            .collect(),
        #[expect(
            clippy::unreachable,
            reason = "the parser rejects an array of arrays, so no Array has this elem_type"
        )]
        ValueType::Array => unreachable!("nested arrays cannot be stored"),
    }
}

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

struct Fnv(u64);

impl Fnv {
    fn new() -> Self {
        Self(FNV_OFFSET)
    }

    fn push(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 ^= u64::from(byte);
            self.0 = self.0.wrapping_mul(FNV_PRIME);
        }
    }

    fn finish(self) -> u64 {
        self.0
    }
}

#[expect(
    clippy::unwrap_used,
    reason = "each arm matches elem_type, so its typed accessor is Some"
)]
fn array_digest(array: Array<'_>) -> u64 {
    let mut fnv = Fnv::new();
    match array.elem_type() {
        ValueType::U8 => {
            for value in array.u8s().unwrap() {
                fnv.push(&value.to_le_bytes());
            }
        }
        ValueType::I8 => {
            for value in array.i8s().unwrap() {
                fnv.push(&value.to_le_bytes());
            }
        }
        ValueType::U16 => {
            for value in array.u16s().unwrap() {
                fnv.push(&value.to_le_bytes());
            }
        }
        ValueType::I16 => {
            for value in array.i16s().unwrap() {
                fnv.push(&value.to_le_bytes());
            }
        }
        ValueType::U32 => {
            for value in array.u32s().unwrap() {
                fnv.push(&value.to_le_bytes());
            }
        }
        ValueType::I32 => {
            for value in array.i32s().unwrap() {
                fnv.push(&value.to_le_bytes());
            }
        }
        ValueType::U64 => {
            for value in array.u64s().unwrap() {
                fnv.push(&value.to_le_bytes());
            }
        }
        ValueType::I64 => {
            for value in array.i64s().unwrap() {
                fnv.push(&value.to_le_bytes());
            }
        }
        ValueType::F32 => {
            for value in array.f32s().unwrap() {
                fnv.push(&value.to_bits().to_le_bytes());
            }
        }
        ValueType::F64 => {
            for value in array.f64s().unwrap() {
                fnv.push(&value.to_bits().to_le_bytes());
            }
        }
        ValueType::Bool => {
            for value in array.bools().unwrap() {
                fnv.push(&[u8::from(value)]);
            }
        }
        ValueType::String => {
            for value in array.strings().unwrap() {
                fnv.push(&(value.len() as u64).to_le_bytes());
                fnv.push(value.as_bytes());
            }
        }
        #[expect(
            clippy::unreachable,
            reason = "the parser rejects an array of arrays, so no Array has this elem_type"
        )]
        ValueType::Array => unreachable!("nested arrays cannot be stored"),
    }
    fnv.finish()
}

fn kind_of(ty: ValueType) -> ScalarKind {
    match ty {
        ValueType::U8 => ScalarKind::U8,
        ValueType::I8 => ScalarKind::I8,
        ValueType::U16 => ScalarKind::U16,
        ValueType::I16 => ScalarKind::I16,
        ValueType::U32 => ScalarKind::U32,
        ValueType::I32 => ScalarKind::I32,
        ValueType::U64 => ScalarKind::U64,
        ValueType::I64 => ScalarKind::I64,
        ValueType::F32 => ScalarKind::F32,
        ValueType::F64 => ScalarKind::F64,
        ValueType::Bool => ScalarKind::Bool,
        ValueType::String => ScalarKind::String,
        #[expect(
            clippy::unreachable,
            reason = "the parser and read_array reject an array of arrays before this call"
        )]
        ValueType::Array => unreachable!("nested arrays cannot be stored"),
    }
}

fn scalar_kind(scalar: &Scalar<'_>) -> ScalarKind {
    match scalar {
        Scalar::U8(_) => ScalarKind::U8,
        Scalar::I8(_) => ScalarKind::I8,
        Scalar::U16(_) => ScalarKind::U16,
        Scalar::I16(_) => ScalarKind::I16,
        Scalar::U32(_) => ScalarKind::U32,
        Scalar::I32(_) => ScalarKind::I32,
        Scalar::U64(_) => ScalarKind::U64,
        Scalar::I64(_) => ScalarKind::I64,
        Scalar::F32Bits(_) => ScalarKind::F32,
        Scalar::F64Bits(_) => ScalarKind::F64,
        Scalar::Bool(_) => ScalarKind::Bool,
        Scalar::String(_) => ScalarKind::String,
    }
}

fn kind_ty(kind: ScalarKind) -> ValueType {
    match kind {
        ScalarKind::U8 => ValueType::U8,
        ScalarKind::I8 => ValueType::I8,
        ScalarKind::U16 => ValueType::U16,
        ScalarKind::I16 => ValueType::I16,
        ScalarKind::U32 => ValueType::U32,
        ScalarKind::I32 => ValueType::I32,
        ScalarKind::U64 => ValueType::U64,
        ScalarKind::I64 => ValueType::I64,
        ScalarKind::F32 => ValueType::F32,
        ScalarKind::F64 => ValueType::F64,
        ScalarKind::Bool => ValueType::Bool,
        ScalarKind::String => ValueType::String,
    }
}

fn scalar_ty(scalar: &Scalar<'_>) -> ValueType {
    kind_ty(scalar_kind(scalar))
}

/// The text of a card, which stops growing at a limit.
struct Text {
    text: String,
    /// The length of the card so far, also of the part that is not kept.
    len: u64,
    max: u64,
    out_of_memory: bool,
}

impl Text {
    fn push_str(&mut self, part: &str) {
        self.len += part.len() as u64;
        if self.len > self.max || self.out_of_memory {
            return;
        }
        match self.text.try_reserve(part.len()) {
            Ok(()) => self.text.push_str(part),
            Err(_) => self.out_of_memory = true,
        }
    }

    fn push(&mut self, c: char) {
        self.push_str(c.encode_utf8(&mut [0; 4]));
    }

    fn finish(self) -> Result<String> {
        let at = At {
            field: "card",
            offset: 0,
        };
        at.check(self.len, "max_card_len", self.max)?;
        match self.out_of_memory {
            true => Err(at.out_of_memory()),
            false => Ok(self.text),
        }
    }
}

fn write_json(card: &Card<'_>, limits: &Limits) -> Result<String> {
    let mut out = Text {
        text: String::new(),
        len: 0,
        max: limits.max_card_len,
        out_of_memory: false,
    };
    out.push_str("{\n");
    write_key(&mut out, 1, "version");
    push_dec(&mut out, card.version);
    end_field(&mut out, true);
    write_key(&mut out, 1, "alignment");
    push_dec(&mut out, card.alignment);
    end_field(&mut out, true);
    write_key(&mut out, 1, "tensor_data_offset");
    push_quoted_dec(&mut out, card.tensor_data_offset);
    end_field(&mut out, true);
    write_key(&mut out, 1, "metadata");
    write_array(&mut out, 1, card.metadata.len(), |out, i| {
        write_meta(out, &card.metadata[i]);
    });
    end_field(&mut out, true);
    write_key(&mut out, 1, "tensors");
    write_array(&mut out, 1, card.tensors.len(), |out, i| {
        write_tensor(out, &card.tensors[i]);
    });
    end_field(&mut out, false);
    out.push_str("}\n");
    out.finish()
}

fn write_meta(out: &mut Text, meta: &Meta<'_>) {
    out.push_str("{\n");
    write_key(out, 3, "key");
    push_json_string(out, meta.key);
    end_field(out, true);
    match &meta.body {
        MetaBody::Scalar(scalar) => {
            write_key(out, 3, "type");
            push_json_string(out, scalar_ty(scalar).name());
            end_field(out, true);
            write_key(out, 3, "value");
            write_scalar(out, scalar);
            end_field(out, false);
        }
        MetaBody::Array {
            elem,
            len,
            head,
            digest,
        } => {
            write_key(out, 3, "type");
            push_json_string(out, ValueType::Array.name());
            end_field(out, true);
            write_key(out, 3, "elem");
            push_json_string(out, kind_ty(*elem).name());
            end_field(out, true);
            write_key(out, 3, "len");
            push_quoted_dec(out, *len);
            end_field(out, true);
            write_key(out, 3, "head");
            write_array(out, 3, head.len(), |out, i| write_scalar(out, &head[i]));
            end_field(out, true);
            write_key(out, 3, "digest");
            push_json_string(out, &format!("{digest:016x}"));
            end_field(out, false);
        }
    }
    indent(out, 2);
    out.push('}');
}

fn write_tensor(out: &mut Text, tensor: &TensorCard<'_>) {
    out.push_str("{\n");
    write_key(out, 3, "name");
    push_json_string(out, tensor.name);
    end_field(out, true);
    write_key(out, 3, "dims");
    write_array(out, 3, tensor.dims.len(), |out, i| {
        push_quoted_dec(out, tensor.dims[i]);
    });
    end_field(out, true);
    write_key(out, 3, "type");
    push_json_string(out, tensor.ggml_type.name());
    end_field(out, true);
    write_key(out, 3, "offset");
    push_quoted_dec(out, tensor.offset);
    end_field(out, false);
    indent(out, 2);
    out.push('}');
}

fn write_array(out: &mut Text, level: usize, len: usize, mut item: impl FnMut(&mut Text, usize)) {
    if len == 0 {
        out.push_str("[]");
        return;
    }
    out.push_str("[\n");
    for i in 0..len {
        indent(out, level + 1);
        item(out, i);
        if i + 1 != len {
            out.push(',');
        }
        out.push('\n');
    }
    indent(out, level);
    out.push(']');
}

fn write_scalar(out: &mut Text, scalar: &Scalar<'_>) {
    match *scalar {
        Scalar::U8(v) => push_dec(out, v),
        Scalar::I8(v) => push_dec(out, v),
        Scalar::U16(v) => push_dec(out, v),
        Scalar::I16(v) => push_dec(out, v),
        Scalar::U32(v) => push_dec(out, v),
        Scalar::I32(v) => push_dec(out, v),
        Scalar::U64(v) => push_quoted_dec(out, v),
        Scalar::I64(v) => push_quoted_dec(out, v),
        Scalar::F32Bits(bits) => push_json_string(out, &format!("{bits:08x}")),
        Scalar::F64Bits(bits) => push_json_string(out, &format!("{bits:016x}")),
        Scalar::Bool(true) => out.push_str("true"),
        Scalar::Bool(false) => out.push_str("false"),
        Scalar::String(text) => push_json_string(out, text),
    }
}

fn push_dec(out: &mut Text, value: impl fmt::Display) {
    out.push_str(&value.to_string());
}

fn push_quoted_dec(out: &mut Text, value: impl fmt::Display) {
    out.push('"');
    push_dec(out, value);
    out.push('"');
}

fn push_json_string(out: &mut Text, text: &str) {
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            ch if u32::from(ch) < 0x20 => {
                out.push_str(&format!("\\u00{:02x}", u32::from(ch)));
            }
            ch => out.push(ch),
        }
    }
    out.push('"');
}

fn write_key(out: &mut Text, level: usize, key: &str) {
    indent(out, level);
    push_json_string(out, key);
    out.push_str(": ");
}

fn end_field(out: &mut Text, comma: bool) {
    if comma {
        out.push(',');
    }
    out.push('\n');
}

fn indent(out: &mut Text, level: usize) {
    for _ in 0..level {
        out.push_str("  ");
    }
}

type WitnessResult<T> = std::result::Result<T, WitnessError>;

struct WitnessCursor<'a> {
    data: &'a [u8],
    pos: usize,
    budget: Budget,
}

impl<'a> WitnessCursor<'a> {
    fn rest(&self) -> usize {
        self.data.len() - self.pos
    }

    fn take(&mut self, n: usize) -> WitnessResult<&'a [u8]> {
        if self.rest() < n {
            return Err(WitnessError::new("truncated"));
        }
        let bytes = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(bytes)
    }

    #[expect(clippy::unwrap_used, reason = "take returned exactly N bytes")]
    fn array<const N: usize>(&mut self) -> WitnessResult<[u8; N]> {
        let bytes = self.take(N)?;
        Ok(bytes.try_into().unwrap())
    }

    fn u32(&mut self) -> WitnessResult<u32> {
        self.array().map(u32::from_le_bytes)
    }

    fn u64(&mut self) -> WitnessResult<u64> {
        self.array().map(u64::from_le_bytes)
    }

    fn fits(&self, count: u64, min_each: usize) -> WitnessResult<()> {
        let max = (self.rest() / min_each) as u64;
        if count > max {
            Err(WitnessError::new("truncated"))
        } else {
            Ok(())
        }
    }

    /// The place `back` bytes before the cursor, for a limit error.
    fn at(&self, field: &'static str, back: usize) -> At {
        At {
            field,
            offset: (self.pos - back) as u64,
        }
    }

    fn utf8(&mut self) -> WitnessResult<&'a str> {
        let len = self.u64()?;
        let n = usize::try_from(len).map_err(|_| WitnessError::new("truncated"))?;
        if n > self.rest() {
            return Err(WitnessError::new("truncated"));
        }
        self.budget.string(len, self.at("witness.string", 8))?;
        let bytes = self.take(n)?;
        std::str::from_utf8(bytes).map_err(|_| WitnessError::new("invalid utf-8"))
    }
}

fn parts_from_witness(bytes: &[u8], limits: Limits) -> WitnessResult<Card<'_>> {
    let mut cur = WitnessCursor {
        data: bytes,
        pos: 0,
        budget: Budget::new(limits),
    };
    cur.budget
        .header(bytes.len() as u64, cur.at("witness", 0))?;
    let magic = cur.take(4)?;
    if magic != WITNESS_MAGIC {
        return Err(WitnessError::new("bad magic"));
    }
    let version =
        u32::try_from(cur.u64()?).map_err(|_| WitnessError::new("version does not fit in u32"))?;
    let alignment = u32::try_from(cur.u64()?)
        .map_err(|_| WitnessError::new("alignment does not fit in u32"))?;
    let tensor_data_offset = cur.u64()?;
    let meta_count = cur.u64()?;
    cur.fits(meta_count, MIN_META_RECORD)?;
    let at = cur.at("witness.kv_count", 8);
    cur.budget.kvs(meta_count, at)?;
    let mut metadata = Vec::new();
    for _ in 0..meta_count {
        let key = cur.utf8()?;
        let type_id = cur.u32()?;
        let body = read_meta_body(&mut cur, type_id)?;
        at.push(&mut metadata, Meta { key, body })?;
    }
    let tensor_count = cur.u64()?;
    cur.fits(tensor_count, MIN_TENSOR_RECORD)?;
    let at = cur.at("witness.tensor_count", 8);
    cur.budget.tensors(tensor_count, at)?;
    let mut tensors = Vec::new();
    for _ in 0..tensor_count {
        at.push(&mut tensors, read_tensor(&mut cur)?)?;
    }
    if cur.pos != cur.data.len() {
        return Err(WitnessError::new("trailing bytes"));
    }
    Ok(Card {
        version,
        alignment,
        tensor_data_offset,
        metadata,
        tensors,
    })
}

fn read_meta_body<'a>(cur: &mut WitnessCursor<'a>, type_id: u32) -> WitnessResult<MetaBody<'a>> {
    let ty = ValueType::from_id(type_id).ok_or(WitnessError::new("unknown value type"))?;
    if ty == ValueType::Array {
        read_array(cur)
    } else {
        Ok(MetaBody::Scalar(read_scalar(cur, ty)?))
    }
}

fn read_array<'a>(cur: &mut WitnessCursor<'a>) -> WitnessResult<MetaBody<'a>> {
    let elem_id = cur.u32()?;
    let elem_ty = ValueType::from_id(elem_id).ok_or(WitnessError::new("unknown value type"))?;
    if elem_ty == ValueType::Array {
        return Err(WitnessError::new("nested array"));
    }
    let len = cur.u64()?;
    let n_sent = cur.u64()?;
    if n_sent != len {
        return Err(WitnessError::new("array length mismatch"));
    }
    let min_each = elem_ty.fixed_size().unwrap_or(8);
    cur.fits(n_sent, min_each)?;
    if elem_ty == ValueType::String {
        let at = cur.at("witness.array_len", 16);
        cur.budget.work(len, at)?;
    }
    let keep = head_len(len);
    let mut head = crate::parser::capped_vec(keep);
    for i in 0..n_sent {
        let scalar = read_scalar(cur, elem_ty)?;
        if i < keep as u64 {
            head.push(scalar);
        }
    }
    let digest = cur.u64()?;
    Ok(MetaBody::Array {
        elem: kind_of(elem_ty),
        len,
        head,
        digest,
    })
}

fn read_scalar<'a>(cur: &mut WitnessCursor<'a>, ty: ValueType) -> WitnessResult<Scalar<'a>> {
    Ok(match ty {
        ValueType::U8 => Scalar::U8(u8::from_le_bytes(cur.array()?)),
        ValueType::I8 => Scalar::I8(i8::from_le_bytes(cur.array()?)),
        ValueType::U16 => Scalar::U16(u16::from_le_bytes(cur.array()?)),
        ValueType::I16 => Scalar::I16(i16::from_le_bytes(cur.array()?)),
        ValueType::U32 => Scalar::U32(cur.u32()?),
        ValueType::I32 => Scalar::I32(i32::from_le_bytes(cur.array()?)),
        ValueType::F32 => Scalar::F32Bits(cur.u32()?),
        ValueType::Bool => {
            let [byte] = cur.array()?;
            if byte > 1 {
                return Err(WitnessError::new("bool is not 0 or 1"));
            }
            Scalar::Bool(byte == 1)
        }
        ValueType::String => Scalar::String(cur.utf8()?),
        ValueType::U64 => Scalar::U64(cur.u64()?),
        ValueType::I64 => Scalar::I64(i64::from_le_bytes(cur.array()?)),
        ValueType::F64 => Scalar::F64Bits(cur.u64()?),
        ValueType::Array => return Err(WitnessError::new("nested array")),
    })
}

fn read_tensor<'a>(cur: &mut WitnessCursor<'a>) -> WitnessResult<TensorCard<'a>> {
    let name = cur.utf8()?;
    let n_dims = cur.u64()?;
    if n_dims > 4 {
        return Err(WitnessError::new("too many dimensions"));
    }
    cur.fits(n_dims, 8)?;
    let mut dims = Vec::new();
    for _ in 0..n_dims {
        dims.push(cur.u64()?);
    }
    let type_id = cur.u32()?;
    let ggml_type = GgmlType::from_id(type_id).ok_or(WitnessError::new("unknown ggml type"))?;
    let offset = cur.u64()?;
    Ok(TensorCard {
        name,
        dims,
        ggml_type,
        offset,
    })
}
