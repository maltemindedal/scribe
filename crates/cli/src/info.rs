//! `scribe info`: print the header of a GGUF file as text or JSON.
//!
//! Every string that comes from the file goes through [`escape`], so a
//! hostile file cannot send control sequences to the terminal in either format.

use std::error::Error;
use std::ffi::OsString;
use std::io::{self, BufWriter, Write};
use std::path::PathBuf;

use gguf::{Array, GgmlType, Gguf, GgufHeader, TensorInfo, Value};

const USAGE: &str = "usage: scribe info [--json] <FILE>";

/// How many elements of an array are shown.
const HEAD: usize = 4;

/// Columns are padded to at most this many characters. A key can be as long
/// as the file, and padding every row to it would square the output size.
const MAX_PAD: usize = 64;

struct Args {
    path: PathBuf,
    json: bool,
}

fn parse(args: impl Iterator<Item = OsString>) -> Result<Args, String> {
    let (mut path, mut json) = (None, false);
    for arg in args {
        if arg == "--json" {
            if json {
                return Err(format!("--json is given twice\n{USAGE}"));
            }
            json = true;
        } else if arg.as_encoded_bytes().starts_with(b"-") {
            // A file name can end up here too, as in `scribe info *`.
            let arg = escape(&arg.display().to_string(), "\\");
            return Err(format!("unknown option '{arg}'\n{USAGE}"));
        } else if path.replace(PathBuf::from(arg)).is_some() {
            return Err(format!("more than one file\n{USAGE}"));
        }
    }
    match path {
        Some(path) => Ok(Args { path, json }),
        None => Err(USAGE.to_owned()),
    }
}

pub fn run(args: impl Iterator<Item = OsString>) -> Result<(), Box<dyn Error>> {
    let args = parse(args)?;
    // The path is in the error of `open`. The names in a parse error come
    // from the file.
    let file = GgufHeader::open(&args.path).map_err(|e| escape(&e.to_string(), "\\"))?;
    let gguf = file
        .parsed()
        .map_err(|e| escape(&format!("{}: {e}", args.path.display()), "\\"))?;

    let mut out = BufWriter::new(io::stdout().lock());
    let written = match args.json {
        true => write_json(&mut out, &gguf),
        false => write_text(&mut out, &gguf),
    };
    Ok(crate::finish(written.and_then(|()| out.flush()))?)
}

/// Replaces control characters, and the common invisible characters that
/// reorder, break or disguise text, with JSON escapes. Also puts a backslash before each
/// character of `also`.
fn escape(text: &str, also: &str) -> String {
    let mut out = String::new();
    for c in text.chars() {
        match c {
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            // All of these are below U+10000, so four digits are enough.
            '\u{ad}'
            | '\u{61c}'
            | '\u{200b}'..='\u{200f}'
            | '\u{2028}'..='\u{202e}'
            | '\u{2060}'..='\u{206f}'
            | '\u{feff}' => out.push_str(&format!("\\u{:04x}", u32::from(c))),
            c if c.is_control() => out.push_str(&format!("\\u{:04x}", u32::from(c))),
            c => {
                if also.contains(c) {
                    out.push('\\');
                }
                out.push(c);
            }
        }
    }
    out
}

/// `text` as a JSON string, which the text output uses too.
fn quoted(text: &str) -> String {
    format!("\"{}\"", escape(text, "\"\\"))
}

/// A key or name for the text output: as is when it is plain printable ASCII,
/// otherwise quoted, so it cannot be taken for another column.
fn name(text: &str) -> String {
    let plain = |b: u8| b.is_ascii_graphic() && b != b'"' && b != b'\\';
    match !text.is_empty() && text.bytes().all(plain) {
        true => text.to_owned(),
        false => quoted(text),
    }
}

/// A value that is not an array. JSON has no NaN or infinities, and many
/// readers round integers above 2^53, so `json` puts both in quotes.
fn scalar(value: Value<'_>, json: bool) -> String {
    let (token, quote) = match value {
        Value::U8(v) => (v.to_string(), false),
        Value::I8(v) => (v.to_string(), false),
        Value::U16(v) => (v.to_string(), false),
        Value::I16(v) => (v.to_string(), false),
        Value::U32(v) => (v.to_string(), false),
        Value::I32(v) => (v.to_string(), false),
        Value::U64(v) => (v.to_string(), true),
        Value::I64(v) => (v.to_string(), true),
        // Debug output is the shortest decimal that reads back as `v`.
        Value::F32(v) if v.is_finite() => (format!("{v:?}"), false),
        Value::F64(v) if v.is_finite() => (format!("{v:?}"), false),
        Value::F32(v) => (non_finite(v.into()).to_owned(), true),
        Value::F64(v) => (non_finite(v).to_owned(), true),
        Value::Bool(v) => (v.to_string(), false),
        Value::String(v) => (quoted(v), false),
        Value::Array(a) => (list(&head(a), json), false),
    };
    match quote && json {
        true => format!("\"{token}\""),
        false => token,
    }
}

fn non_finite(v: f64) -> &'static str {
    match v {
        f64::INFINITY => "Infinity",
        f64::NEG_INFINITY => "-Infinity",
        _ => "NaN",
    }
}

/// The first [`HEAD`] elements.
fn head<'a>(array: Array<'a>) -> Vec<Value<'a>> {
    macro_rules! first {
        ($($iter:ident => $variant:ident,)*) => {$(
            if let Some(items) = array.$iter() {
                return items.take(HEAD).map(Value::$variant).collect();
            }
        )*};
    }
    first! {
        u8s => U8,
        i8s => I8,
        u16s => U16,
        i16s => I16,
        u32s => U32,
        i32s => I32,
        u64s => U64,
        i64s => I64,
        f32s => F32,
        f64s => F64,
        bools => Bool,
        strings => String,
    }
    Vec::new()
}

fn list(values: &[Value<'_>], json: bool) -> String {
    let items: Vec<String> = values.iter().map(|v| scalar(*v, json)).collect();
    format!("[{}]", items.join(", "))
}

fn architecture<'a>(gguf: &Gguf<'a>) -> Option<&'a str> {
    gguf.get("general.architecture")?.as_str()
}

/// The operations of the forward pass that Scribe has for this type today.
/// `full` is all of them: `model` runs only F32 weights. `embedding_row` is
/// `kernels::scalar::embedding_row_q8_0`, which `model` does not use yet.
/// `kernels::scalar::dequantize_row` does not count for any type. It only
/// decodes blocks, and `model` does not use it.
fn kernel(ty: GgmlType) -> &'static str {
    match ty {
        GgmlType::F32 => "full",
        GgmlType::Q8_0 => "embedding_row",
        _ => "none",
    }
}

/// The tensors of one type.
struct TypeRow {
    ty: GgmlType,
    tensors: usize,
    bytes: u64,
    /// `bytes` as a percentage of all tensor bytes, or 0 if there are none.
    percent: f64,
    /// Whether a Scribe load hands out tensors of this type.
    view: bool,
}

/// One row per type, the largest first. Ties keep the file order.
fn type_rows(gguf: &Gguf<'_>) -> Vec<TypeRow> {
    let unsupported = gguf.unsupported_types();
    let total = tensor_bytes(gguf.tensors());
    let mut rows: Vec<TypeRow> = Vec::new();
    for t in gguf.tensors() {
        match rows.iter_mut().find(|row| row.ty == t.ggml_type) {
            Some(row) => {
                row.tensors += 1;
                row.bytes += t.size;
            }
            None => rows.push(TypeRow {
                ty: t.ggml_type,
                tensors: 1,
                bytes: t.size,
                percent: 0.0,
                view: !unsupported.contains(&t.ggml_type),
            }),
        }
    }
    for row in &mut rows {
        row.percent = row.bytes as f64 * 100.0 / total.max(1) as f64;
    }
    rows.sort_by_key(|row| std::cmp::Reverse(row.bytes));
    rows
}

/// Bytes of all tensors without the padding between them. The parser checked
/// that they lie side by side in the file, so the sum cannot overflow.
fn tensor_bytes(tensors: &[TensorInfo<'_>]) -> u64 {
    tensors.iter().map(|t| t.size).sum()
}

fn write_text(out: &mut impl Write, gguf: &Gguf<'_>) -> io::Result<()> {
    let arch = architecture(gguf).map_or("(not set)".to_owned(), name);
    writeln!(out, "GGUF version:       {}", gguf.version())?;
    writeln!(out, "Alignment:          {}", gguf.alignment())?;
    writeln!(out, "Architecture:       {arch}")?;
    writeln!(out, "Tensor data offset: {}", gguf.tensor_data_offset())?;

    writeln!(out, "\nMetadata: {}", gguf.kvs().len())?;
    let rows = gguf.kvs().iter().map(|(key, value)| match value {
        Value::Array(a) => {
            let mut shown = list(&head(*a), false);
            if a.len() > HEAD as u64 {
                shown.truncate(shown.len() - 1);
                shown.push_str(", ...]");
            }
            let ty = format!("[{}; {}]", a.elem_type().name(), a.len());
            [name(key), ty, shown]
        }
        value => [
            name(key),
            type_name(value).to_owned(),
            scalar(*value, false),
        ],
    });
    write_table(out, ["key", "type", "value"], "lll", rows.collect())?;

    write!(out, "\nTensors: {}", gguf.tensors().len())?;
    if !gguf.tensors().is_empty() {
        write!(
            out,
            " (dims in ggml order, offsets from the tensor data offset)"
        )?;
    }
    writeln!(out)?;
    let rows = gguf.tensors().iter().map(|t| {
        [
            name(t.name),
            format!("{:?}", t.dims()),
            t.ggml_type.to_string(),
            t.size.to_string(),
            t.offset.to_string(),
        ]
    });
    let columns = ["name", "dims", "type", "bytes", "offset"];
    write_table(out, columns, "lllrr", rows.collect())?;

    let types = type_rows(gguf);
    write!(out, "\nTypes: {}", types.len())?;
    if !types.is_empty() {
        let total = tensor_bytes(gguf.tensors());
        write!(out, " ({total} bytes of tensor data)")?;
    }
    writeln!(out)?;
    let rows = types.iter().map(|row| {
        [
            row.ty.to_string(),
            row.tensors.to_string(),
            row.bytes.to_string(),
            format!("{:.2}%", row.percent),
            // The parser rejects a type id it does not know.
            "yes".to_owned(),
            if row.view { "yes" } else { "no" }.to_owned(),
            kernel(row.ty).to_owned(),
        ]
    });
    let columns = [
        "type",
        "tensors",
        "bytes",
        "share",
        "recognized",
        "view",
        "kernel",
    ];
    write_table(out, columns, "lrrrlll", rows.collect())
}

/// Writes the header and rows with two spaces before each column. `align` has
/// one `l` or `r` per column. Without rows it writes nothing.
fn write_table<const N: usize>(
    out: &mut impl Write,
    header: [&str; N],
    align: &str,
    rows: Vec<[String; N]>,
) -> io::Result<()> {
    if rows.is_empty() {
        return Ok(());
    }
    let mut widths = header.map(str::len);
    for row in &rows {
        for (width, cell) in widths.iter_mut().zip(row) {
            let len = cell.chars().count();
            if len <= MAX_PAD {
                *width = len.max(*width);
            }
        }
    }
    for row in std::iter::once(&header.map(str::to_owned)).chain(&rows) {
        for (i, ((cell, align), &width)) in row.iter().zip(align.chars()).zip(&widths).enumerate() {
            match align {
                'r' => write!(out, "  {cell:>width$}")?,
                // No spaces at the end of a line.
                _ if i + 1 == N => write!(out, "  {cell}")?,
                _ => write!(out, "  {cell:<width$}")?,
            }
        }
        writeln!(out)?;
    }
    Ok(())
}

fn type_name(value: &Value<'_>) -> &'static str {
    match value {
        Value::U8(_) => "u8",
        Value::I8(_) => "i8",
        Value::U16(_) => "u16",
        Value::I16(_) => "i16",
        Value::U32(_) => "u32",
        Value::I32(_) => "i32",
        Value::U64(_) => "u64",
        Value::I64(_) => "i64",
        Value::F32(_) => "f32",
        Value::F64(_) => "f64",
        Value::Bool(_) => "bool",
        Value::String(_) => "string",
        Value::Array(_) => "array",
    }
}

/// `docs/reference/cli.md` documents this format, including its field order.
fn write_json(out: &mut impl Write, gguf: &Gguf<'_>) -> io::Result<()> {
    let arch = architecture(gguf).map_or("null".to_owned(), quoted);
    writeln!(out, "{{")?;
    writeln!(out, "  \"version\": {},", gguf.version())?;
    writeln!(out, "  \"alignment\": {},", gguf.alignment())?;
    writeln!(out, "  \"architecture\": {arch},")?;
    let data = gguf.tensor_data_offset();
    writeln!(out, "  \"tensor_data_offset\": \"{data}\",")?;

    write_entries(out, "metadata", gguf.kvs(), |(key, value)| {
        let (key, ty) = (quoted(key), type_name(value));
        let shown = scalar(*value, true);
        match value {
            Value::Array(a) => {
                let (elem, len) = (a.elem_type().name(), a.len());
                format!(
                    r#""key": {key}, "type": "{ty}", "elem": "{elem}", "len": "{len}", "head": {shown}"#
                )
            }
            _ => format!(r#""key": {key}, "type": "{ty}", "value": {shown}"#),
        }
    })?;
    writeln!(out, ",")?;

    write_entries(out, "tensors", gguf.tensors(), |t| {
        let dims: Vec<String> = t.dims().iter().map(|d| format!("\"{d}\"")).collect();
        format!(
            r#""name": {}, "dims": [{}], "type": "{}", "bytes": "{}", "offset": "{}""#,
            quoted(t.name),
            dims.join(", "),
            t.ggml_type,
            t.size,
            t.offset
        )
    })?;
    writeln!(out, ",")?;

    let total = tensor_bytes(gguf.tensors());
    writeln!(out, "  \"tensor_bytes\": \"{total}\",")?;
    write_entries(out, "types", &type_rows(gguf), |row| {
        format!(
            r#""type": "{}", "tensors": {}, "bytes": "{}", "percent": {:.2}, "recognized": true, "view": {}, "kernel": "{}""#,
            row.ty,
            row.tensors,
            row.bytes,
            row.percent,
            row.view,
            kernel(row.ty)
        )
    })?;
    writeln!(out, "\n}}")
}

/// Writes `"key": [...]` with one object per line and no newline at the end.
fn write_entries<T>(
    out: &mut impl Write,
    key: &str,
    items: &[T],
    fields: impl Fn(&T) -> String,
) -> io::Result<()> {
    write!(out, "  \"{key}\": [")?;
    for (i, item) in items.iter().enumerate() {
        let comma = if i > 0 { "," } else { "" };
        write!(out, "{comma}\n    {{{}}}", fields(item))?;
    }
    if !items.is_empty() {
        write!(out, "\n  ")?;
    }
    write!(out, "]")
}
