//! Runs `scribe info` as a process on small generated files.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "test code: a failed unwrap is the test failing"
)]

use std::ffi::{OsStr, OsString};
use std::io::Write;
use std::os::unix::ffi::OsStringExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

use gguf::GgmlType;

#[path = "../../../tools/tiny-model/tiny_model.rs"]
#[allow(dead_code, reason = "this test needs only part of the generator")]
mod tiny_model;

const USAGE: &str = "usage: scribe info [--json] <FILE>";

// GGUF value type ids.
const U8: u32 = 0;
const I32: u32 = 5;
const F32: u32 = 6;
const BOOL: u32 = 7;
const STRING: u32 = 8;
const U64: u32 = 10;
const I64: u32 = 11;
const F64: u32 = 12;

// ggml type ids.
const T_F32: u32 = 0;
const T_F16: u32 = 1;
const T_Q8_0: u32 = 8;
const T_IQ2_XS: u32 = 17;

fn text(s: &str) -> Vec<u8> {
    let mut out = (s.len() as u64).to_le_bytes().to_vec();
    out.extend(s.as_bytes());
    out
}

/// A GGUF v3 file with alignment 32 and zeroed tensor data.
#[derive(Default)]
struct Gguf {
    kvs: Vec<u8>,
    n_kv: u64,
    infos: Vec<u8>,
    n_tensors: u64,
    data_len: u64,
}

impl Gguf {
    fn kv(mut self, key: &str, ty: u32, value: &[u8]) -> Self {
        self.kvs.extend(text(key));
        self.kvs.extend(ty.to_le_bytes());
        self.kvs.extend(value);
        self.n_kv += 1;
        self
    }

    fn array(self, key: &str, elem: u32, items: &[Vec<u8>]) -> Self {
        let mut value = elem.to_le_bytes().to_vec();
        value.extend((items.len() as u64).to_le_bytes());
        value.extend(items.concat());
        self.kv(key, 9, &value)
    }

    fn tensor(mut self, name: &str, ty: u32, dims: &[u64], size: u64) -> Self {
        self.infos.extend(text(name));
        self.infos.extend((dims.len() as u32).to_le_bytes());
        self.infos.extend(dims.iter().flat_map(|d| d.to_le_bytes()));
        self.infos.extend(ty.to_le_bytes());
        self.infos.extend(self.data_len.to_le_bytes());
        self.n_tensors += 1;
        self.data_len += size.next_multiple_of(32);
        self
    }

    fn header(&self) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend(3u32.to_le_bytes());
        out.extend(self.n_tensors.to_le_bytes());
        out.extend(self.n_kv.to_le_bytes());
        out.extend(&self.kvs);
        out.extend(&self.infos);
        out.resize(out.len().next_multiple_of(32), 0);
        out
    }

    fn bytes(&self) -> Vec<u8> {
        let mut out = self.header();
        out.resize(out.len() + self.data_len as usize, 0);
        out
    }
}

/// Values of most types (`every_value_type_is_printed` has the rest),
/// characters a terminal acts on, an empty tensor, a tensor
/// without dimensions, and three types with different support.
fn fixture() -> Gguf {
    Gguf::default()
        .kv("general.architecture", STRING, &text("llama"))
        .kv(
            "evil\u{1b}[31m\u{7f}\u{9b}\u{202e}",
            STRING,
            &text("\"\\\n\r\t\u{0}\u{1b}]0;x\u{7}ü"),
        )
        .kv("max", U64, &u64::MAX.to_le_bytes())
        .kv("min", I64, &i64::MIN.to_le_bytes())
        .kv("byte", U8, &[255])
        .kv("yes", BOOL, &[1])
        .kv("tenth", F32, &0.1f32.to_le_bytes())
        .kv("negative zero", F32, &(-0.0f32).to_le_bytes())
        .kv("nan", F32, &f32::NAN.to_le_bytes())
        .kv("inf", F64, &f64::INFINITY.to_le_bytes())
        .kv("-inf", F64, &f64::NEG_INFINITY.to_le_bytes())
        .array(
            "ids",
            I32,
            &[-1i32, 2, 3, 4, 5].map(|v| v.to_le_bytes().to_vec()),
        )
        .array(
            "four",
            F32,
            &[1.0, f32::NAN, 1e-6, 1e20].map(|v| v.to_le_bytes().to_vec()),
        )
        .array("none", STRING, &[])
        .array(
            "words",
            STRING,
            &["a", "\u{1b}", "", "\u{2028}", "e"].map(text),
        )
        .tensor("scalar", T_F32, &[], 4)
        .tensor("token_embd.weight", T_Q8_0, &[32, 2], 68)
        .tensor("empty\u{1b}c", T_F32, &[4, 0], 0)
        .tensor("half", T_F16, &[2], 4)
        .tensor("norm", T_F32, &[3], 12)
}

const TEXT: &str = r#"GGUF version:       3
Alignment:          32
Architecture:       llama
Tensor data offset: 736

Metadata: 15
  key                                 type         value
  general.architecture                string       "llama"
  "evil\u001b[31m\u007f\u009b\u202e"  string       "\"\\\n\r\t\u0000\u001b]0;x\u0007ü"
  max                                 u64          18446744073709551615
  min                                 i64          -9223372036854775808
  byte                                u8           255
  yes                                 bool         true
  tenth                               f32          0.1
  "negative zero"                     f32          -0.0
  nan                                 f32          NaN
  inf                                 f64          Infinity
  -inf                                f64          -Infinity
  ids                                 [i32; 5]     [-1, 2, 3, 4, ...]
  four                                [f32; 4]     [1.0, NaN, 1e-6, 1e20]
  none                                [string; 0]  []
  words                               [string; 5]  ["a", "\u001b", "", "\u2028", ...]

Tensors: 5 (dims in ggml order, offsets from the tensor data offset)
  name               dims     type  bytes  offset
  scalar             []       f32       4       0
  token_embd.weight  [32, 2]  q8_0     68      32
  "empty\u001bc"     [4, 0]   f32       0     128
  half               [2]      f16       4     128
  norm               [3]      f32      12     160

Types: 3 (88 bytes of tensor data)
  type  tensors  bytes   share  recognized  view  kernel
  q8_0        1     68  77.27%  yes         yes   decoded
  f32         3     16  18.18%  yes         yes   full
  f16         1      4   4.55%  yes         yes   decoded
"#;

const JSON: &str = r#"{
  "version": 3,
  "alignment": 32,
  "architecture": "llama",
  "tensor_data_offset": "736",
  "metadata": [
    {"key": "general.architecture", "type": "string", "value": "llama"},
    {"key": "evil\u001b[31m\u007f\u009b\u202e", "type": "string", "value": "\"\\\n\r\t\u0000\u001b]0;x\u0007ü"},
    {"key": "max", "type": "u64", "value": "18446744073709551615"},
    {"key": "min", "type": "i64", "value": "-9223372036854775808"},
    {"key": "byte", "type": "u8", "value": 255},
    {"key": "yes", "type": "bool", "value": true},
    {"key": "tenth", "type": "f32", "value": 0.1},
    {"key": "negative zero", "type": "f32", "value": -0.0},
    {"key": "nan", "type": "f32", "value": "NaN"},
    {"key": "inf", "type": "f64", "value": "Infinity"},
    {"key": "-inf", "type": "f64", "value": "-Infinity"},
    {"key": "ids", "type": "array", "elem": "i32", "len": "5", "head": [-1, 2, 3, 4]},
    {"key": "four", "type": "array", "elem": "f32", "len": "4", "head": [1.0, "NaN", 1e-6, 1e20]},
    {"key": "none", "type": "array", "elem": "string", "len": "0", "head": []},
    {"key": "words", "type": "array", "elem": "string", "len": "5", "head": ["a", "\u001b", "", "\u2028"]}
  ],
  "tensors": [
    {"name": "scalar", "dims": [], "type": "f32", "bytes": "4", "offset": "0"},
    {"name": "token_embd.weight", "dims": ["32", "2"], "type": "q8_0", "bytes": "68", "offset": "32"},
    {"name": "empty\u001bc", "dims": ["4", "0"], "type": "f32", "bytes": "0", "offset": "128"},
    {"name": "half", "dims": ["2"], "type": "f16", "bytes": "4", "offset": "128"},
    {"name": "norm", "dims": ["3"], "type": "f32", "bytes": "12", "offset": "160"}
  ],
  "tensor_bytes": "88",
  "types": [
    {"type": "q8_0", "tensors": 1, "bytes": "68", "percent": 77.27, "recognized": true, "view": true, "kernel": "decoded"},
    {"type": "f32", "tensors": 3, "bytes": "16", "percent": 18.18, "recognized": true, "view": true, "kernel": "full"},
    {"type": "f16", "tensors": 1, "bytes": "4", "percent": 4.55, "recognized": true, "view": true, "kernel": "decoded"}
  ]
}
"#;

/// A private directory, removed on drop.
struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Self {
        let name = format!("scribe-info-{}-{tag}", std::process::id());
        let dir = std::env::temp_dir().join(name);
        std::fs::create_dir(&dir).unwrap();
        Scratch(dir)
    }

    fn file(&self, bytes: &[u8]) -> PathBuf {
        let path = self.0.join("model.gguf");
        std::fs::write(&path, bytes).unwrap();
        path
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn scribe<S: AsRef<OsStr>>(args: &[S]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_scribe"))
        .args(args)
        .output()
        .unwrap()
}

fn info(options: &[&str], path: &Path) -> Output {
    let mut args: Vec<&OsStr> = vec!["info".as_ref()];
    args.extend(options.iter().map(OsStr::new));
    args.push(path.as_os_str());
    scribe(&args)
}

/// Stdout of a run that must succeed without writing to stderr.
#[track_caller]
fn stdout(out: Output) -> String {
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert_eq!((out.status.code(), stderr.as_str()), (Some(0), ""));
    String::from_utf8(out.stdout).unwrap()
}

/// Stderr of a run that must exit 1 without writing to stdout.
#[track_caller]
fn stderr(out: Output) -> String {
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert_eq!(out.status.code(), Some(1), "{stderr}");
    assert_eq!(out.stdout, b"");
    stderr
}

#[test]
fn text_output_of_the_fixture() {
    let scratch = Scratch::new("text");
    // `TEXT` and `JSON` give this as the tensor data offset.
    assert_eq!(fixture().header().len(), 736);
    let out = stdout(info(&[], &scratch.file(&fixture().bytes())));
    assert_eq!(out, TEXT);
    assert!(out.chars().all(|c| c == '\n' || !c.is_control()));
}

#[test]
fn json_output_of_the_fixture() {
    let scratch = Scratch::new("json");
    let path = scratch.file(&fixture().bytes());
    let out = stdout(info(&["--json"], &path));
    assert_eq!(out, JSON);
    let after: [&OsStr; 3] = ["info".as_ref(), path.as_ref(), "--json".as_ref()];
    assert_eq!(stdout(scribe(&after)), JSON);
}

#[test]
fn every_value_type_is_printed() {
    let scratch = Scratch::new("values");
    // Type id, name, the bytes of one value, and how text and JSON show it.
    let types: [(u32, &str, Vec<u8>, &str, &str); 12] = [
        (0, "u8", vec![200], "200", "200"),
        (1, "i8", vec![0x80], "-128", "-128"),
        (2, "u16", 65535u16.to_le_bytes().into(), "65535", "65535"),
        (3, "i16", (-300i16).to_le_bytes().into(), "-300", "-300"),
        (
            4,
            "u32",
            u32::MAX.to_le_bytes().into(),
            "4294967295",
            "4294967295",
        ),
        (
            5,
            "i32",
            (-70000i32).to_le_bytes().into(),
            "-70000",
            "-70000",
        ),
        (6, "f32", 0.5f32.to_le_bytes().into(), "0.5", "0.5"),
        (7, "bool", vec![1], "true", "true"),
        (8, "string", text("s"), "\"s\"", "\"s\""),
        (
            10,
            "u64",
            (1u64 << 40).to_le_bytes().into(),
            "1099511627776",
            "\"1099511627776\"",
        ),
        (11, "i64", (-5i64).to_le_bytes().into(), "-5", "\"-5\""),
        (12, "f64", 0.1f64.to_le_bytes().into(), "0.1", "0.1"),
    ];
    // 6 characters but 10 bytes, and the longest of the other keys has 7.
    let mut file = Gguf::default().kv("üüüü", BOOL, &[0]);
    let mut rows = String::from("  key      type         value\n  \"üüüü\"   bool         false\n");
    let mut json = String::from("    {\"key\": \"üüüü\", \"type\": \"bool\", \"value\": false}");
    for (id, name, value, shown, quoted) in types {
        let array = format!("{name}s");
        file = file
            .kv(name, id, &value)
            .array(&array, id, &[value.clone(), value]);
        let ty = format!("[{name}; 2]");
        rows += &format!("  {name:<7}  {name:<11}  {shown}\n");
        rows += &format!("  {array:<7}  {ty:<11}  [{shown}, {shown}]\n");
        json += &format!(
            ",\n    {{\"key\": \"{name}\", \"type\": \"{name}\", \"value\": {quoted}}},\n    \
             {{\"key\": \"{array}\", \"type\": \"array\", \"elem\": \"{name}\", \"len\": \"2\", \
             \"head\": [{quoted}, {quoted}]}}"
        );
    }
    let path = scratch.file(&file.bytes());
    let out = stdout(info(&[], &path));
    let (_, metadata) = out.split_once("\nMetadata: 25\n").unwrap();
    assert_eq!(metadata, format!("{rows}\nTensors: 0\n\nTypes: 0\n"));
    let out = stdout(info(&["--json"], &path));
    let (_, metadata) = out.split_once("  \"metadata\": [\n").unwrap();
    assert_eq!(metadata.split_once("\n  ],\n").unwrap().0, json);
}

#[test]
fn the_architecture_is_escaped_and_must_be_a_string() {
    let scratch = Scratch::new("arch");
    let both = |file: Gguf| {
        let path = scratch.file(&file.bytes());
        (stdout(info(&[], &path)), stdout(info(&["--json"], &path)))
    };
    let (out, json) =
        both(Gguf::default().kv("general.architecture", STRING, &text("a\u{1b}[2J\"\n")));
    let want = r#""a\u001b[2J\"\n""#;
    assert!(
        out.contains(&format!("\nArchitecture:       {want}\n")),
        "{out}"
    );
    assert!(
        json.contains(&format!("\n  \"architecture\": {want},\n")),
        "{json}"
    );

    let (out, json) = both(Gguf::default().kv("general.architecture", U8, &[1]));
    assert!(out.contains("\nArchitecture:       (not set)\n"), "{out}");
    assert!(json.contains("\n  \"architecture\": null,\n"), "{json}");
}

/// Pipes `json` through Python's `json` module, with everything RFC 8259 does
/// not allow or leaves open turned into an error, then runs `checks`.
#[track_caller]
fn python_reads(json: &str, checks: &str) {
    const READ: &str = r#"
import json, sys

def fail(name):
    raise ValueError("not JSON: " + name)

def unique(pairs):
    assert len(dict(pairs)) == len(pairs), pairs
    return dict(pairs)

raw = sys.stdin.buffer.read()
assert all(b >= 0x20 or b == 0x0A for b in raw) and 0x7F not in raw
doc = json.loads(raw.decode("utf-8"), parse_constant=fail, object_pairs_hook=unique)
sizes = [int(t["bytes"]) for t in doc["tensors"]]
assert sum(sizes) == int(doc["tensor_bytes"]) == sum(int(t["bytes"]) for t in doc["types"])
assert sum(t["tensors"] for t in doc["types"]) == len(sizes)
for row in doc["types"]:
    mine = [int(t["bytes"]) for t in doc["tensors"] if t["type"] == row["type"]]
    assert (len(mine), sum(mine)) == (row["tensors"], int(row["bytes"])), row
meta = {m["key"]: m.get("value") for m in doc["metadata"]}
"#;
    // -I keeps the working directory and the environment out of `import`.
    let mut child = Command::new("python3")
        .args(["-I", "-c", &format!("{READ}{checks}")])
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("this test needs python3 to read the JSON");
    let sent = child.stdin.take().unwrap().write_all(json.as_bytes());
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    sent.unwrap();
}

#[test]
fn an_independent_reader_agrees_on_the_json() {
    let scratch = Scratch::new("python");
    let out = stdout(info(&["--json"], &scratch.file(&fixture().bytes())));
    python_reads(
        &out,
        r#"
assert list(doc) == ["version", "alignment", "architecture", "tensor_data_offset",
                     "metadata", "tensors", "tensor_bytes", "types"]
assert meta["evil\x1b[31m\x7f\x9b\u202e"] == "\"\\\n\r\t\x00\x1b]0;x\x07\u00fc"
assert int(meta["max"]) == 2**64 - 1 and int(meta["min"]) == -2**63
assert str(meta["negative zero"]) == "-0.0" and meta["tenth"] == 0.1
assert [meta[k] for k in ("nan", "inf", "-inf")] == ["NaN", "Infinity", "-Infinity"]
assert doc["tensors"][2] == {"name": "empty\x1bc", "dims": ["4", "0"], "type": "f32",
                             "bytes": "0", "offset": "128"}
"#,
    );
}

#[test]
fn a_file_without_metadata_or_tensors_is_listed() {
    let scratch = Scratch::new("bare");
    let path = scratch.file(&Gguf::default().bytes());
    let want = "GGUF version:       3
Alignment:          32
Architecture:       (not set)
Tensor data offset: 24

Metadata: 0

Tensors: 0

Types: 0
";
    assert_eq!(stdout(info(&[], &path)), want);
    let want = r#"{
  "version": 3,
  "alignment": 32,
  "architecture": null,
  "tensor_data_offset": "24",
  "metadata": [],
  "tensors": [],
  "tensor_bytes": "0",
  "types": []
}
"#;
    assert_eq!(stdout(info(&["--json"], &path)), want);
}

#[test]
fn only_empty_tensors_give_a_zero_share() {
    let scratch = Scratch::new("zero");
    let path = scratch.file(&Gguf::default().tensor("e", T_F32, &[0], 0).bytes());
    let out = stdout(info(&[], &path));
    assert!(
        out.ends_with("  f32         1      0  0.00%  yes         yes   full\n"),
        "{out}"
    );
    let json = stdout(info(&["--json"], &path));
    assert!(
        json.contains(r#""bytes": "0", "percent": 0.00, "#),
        "{json}"
    );
}

#[test]
fn types_are_sorted_by_bytes_and_ties_keep_file_order() {
    let scratch = Scratch::new("order");
    let file = Gguf::default()
        .tensor("a", T_F16, &[2], 4)
        .tensor("b", T_F32, &[1], 4)
        .tensor("c", T_Q8_0, &[32], 34);
    let out = stdout(info(&[], &scratch.file(&file.bytes())));
    let rows = "
  q8_0        1     34  80.95%  yes         yes   decoded
  f16         1      4   9.52%  yes         yes   decoded
  f32         1      4   9.52%  yes         yes   full
";
    assert!(out.ends_with(rows), "{out}");
}

#[test]
fn a_type_scribe_cannot_load_is_still_listed() {
    let scratch = Scratch::new("unsupported");
    let file = Gguf::default()
        .tensor("a", T_IQ2_XS, &[256], 74)
        .tensor("b", T_F32, &[1], 4);
    let out = stdout(info(&[], &scratch.file(&file.bytes())));
    let rows = "
  iq2_xs        1     74  94.87%  yes         no    none
  f32           1      4   5.13%  yes         yes   full
";
    assert!(out.ends_with(rows), "{out}");
}

#[test]
fn every_ggml_type_is_described() {
    let scratch = Scratch::new("types");
    let types: Vec<GgmlType> = (0..256).filter_map(GgmlType::from_id).collect();
    let mut file = Gguf::default();
    for ty in &types {
        file = file.tensor(ty.name(), ty.id(), &[ty.block_size()], ty.type_size());
    }
    let out = stdout(info(&[], &scratch.file(&file.bytes())));
    let rows = out.split_once("\nTypes: ").unwrap().1;
    let find = |view: &str, kernel: &str| -> Vec<&str> {
        let end = format!("  yes         {view:<4}  {kernel}");
        let mut names: Vec<&str> = rows
            .lines()
            .filter(|row| row.ends_with(&end))
            .map(|row| row.split_whitespace().next().unwrap())
            .collect();
        names.sort_unstable();
        names
    };
    assert_eq!(find("yes", "full"), ["f32"]);
    assert_eq!(find("yes", "decoded"), ["bf16", "f16", "q8_0"]);
    let loads = [
        "f64", "i16", "i32", "i64", "i8", "q2_K", "q3_K", "q4_0", "q4_1", "q4_K", "q5_0", "q5_1",
        "q5_K", "q6_K", "q8_K",
    ];
    assert_eq!(find("yes", "none"), loads);
    assert_eq!(find("no", "none").len(), types.len() - loads.len() - 4);
}

/// The `kernel` column is written by hand. This fails when `model` runs one of
/// these types while the column says `none`, and the other way round.
#[test]
fn the_kernel_column_says_which_types_run() {
    let scratch = Scratch::new("kernel");
    let tiny = tiny_model::TinyModel::new();
    for ty in [
        GgmlType::F32,
        GgmlType::F16,
        GgmlType::Bf16,
        GgmlType::Q4_0,
        GgmlType::Q4_1,
        GgmlType::Q5_0,
        GgmlType::Q5_1,
        GgmlType::Q8_0,
    ] {
        let mut file = Gguf::default();
        for (key, value) in &tiny.meta {
            file = match value {
                tiny_model::Meta::U32(v) => file.kv(key, 4, &v.to_le_bytes()),
                tiny_model::Meta::F32(v) => file.kv(key, F32, &v.to_le_bytes()),
                tiny_model::Meta::Str(v) => file.kv(key, STRING, &text(v)),
            };
        }
        for w in &tiny.weights {
            let ty = match w.name == "blk.0.attn_q.weight" {
                true => ty,
                false => GgmlType::F32,
            };
            let size = w.data.len() as u64 / ty.block_size() * ty.type_size();
            file = file.tensor(&w.name, ty.id(), &w.dims, size);
        }
        let path = scratch.file(&file.bytes());
        let dump = scratch.0.join("dump");
        let args: [&OsStr; 6] = [
            "dump-logits".as_ref(),
            path.as_ref(),
            "--ids".as_ref(),
            "1".as_ref(),
            "--dump-dir".as_ref(),
            dump.as_ref(),
        ];
        let ran = scribe(&args);
        let out = stdout(info(&[], &path));
        let row = out
            .lines()
            .rfind(|l| l.split_whitespace().next() == Some(ty.name()));
        if !row.unwrap().ends_with("  none") {
            assert!(ran.status.success(), "{ty}: {ran:?}");
        } else {
            let err = stderr(ran);
            assert!(
                err.contains("is not supported yet, only f32"),
                "{ty}: {err}"
            );
        }
    }
}

/// Each listed character, with both ends of every range, and text that looks
/// like an escape already.
#[test]
fn every_listed_character_is_escaped() {
    let scratch = Scratch::new("listed");
    let key =
        "\u{ad}\u{61c}\u{200b}\u{200f}\u{2028}\u{202e}\u{2060}\u{206f}\u{feff}\u{80}\u{9f}\u{1f}";
    let file = Gguf::default()
        .kv(key, U8, &[1])
        .kv("a\\u001b", U8, &[2])
        .kv("a\"b", U8, &[3]);
    let out = stdout(info(&[], &scratch.file(&file.bytes())));
    let escaped = r"\u00ad\u061c\u200b\u200f\u2028\u202e\u2060\u206f\ufeff\u0080\u009f\u001f";
    for row in [
        format!("  \"{escaped}\"  u8    1\n"),
        r#"  "a\\u001b" "#.to_owned(),
        r#"  "a\"b" "#.to_owned(),
    ] {
        assert!(out.contains(&row), "{row} in {out}");
    }
}

#[test]
fn bad_arguments_exit_1() {
    for (args, want) in [
        (&[][..], USAGE.to_owned()),
        (&["--json"], USAGE.to_owned()),
        (&["a", "b"], format!("more than one file\n{USAGE}")),
        (&["a", "--x"], format!("unknown option '--x'\n{USAGE}")),
        (&["-"], format!("unknown option '-'\n{USAGE}")),
        (
            &["-\u{1b}[31m\n"],
            format!("unknown option '-\\u001b[31m\\n'\n{USAGE}"),
        ),
        (
            &["--json", "a", "--json"],
            format!("--json is given twice\n{USAGE}"),
        ),
    ] {
        let mut all = vec!["info"];
        all.extend(args);
        assert_eq!(stderr(scribe(&all)), format!("error: {want}\n"), "{args:?}");
    }
}

#[test]
fn a_missing_file_is_an_error() {
    let scratch = Scratch::new("missing");
    let path = scratch.0.join("no\u{1b}.gguf");
    assert_eq!(
        stderr(info(&[], &path)),
        format!(
            "error: opening {}/no\\u001b.gguf: No such file or directory (os error 2)\n",
            scratch.0.display()
        )
    );
}

#[test]
fn a_truncated_file_is_an_error() {
    let scratch = Scratch::new("truncated");
    let (bytes, header) = (fixture().bytes(), fixture().header().len());
    for len in [0, 3, 23, 200, header - 1, header, bytes.len() - 32] {
        let path = scratch.file(&bytes[..len]);
        for options in [&[][..], &["--json"]] {
            let err = stderr(info(options, &path));
            let want = format!("error: {}: invalid GGUF at byte ", path.display());
            assert!(err.starts_with(&want), "{len}: {err}");
        }
    }
}

/// Valid files that cost more to read than the limits of `gguf` allow.
#[test]
fn a_file_over_a_limit_is_an_error() {
    let scratch = Scratch::new("limits");
    let mut pairs = Gguf::default();
    for i in 0..4097 {
        pairs = pairs.kv(&format!("k{i}"), U8, &[1]);
    }
    let long = "x".repeat((48 << 20) + 1);
    let string = Gguf::default().kv("k", STRING, &text(&long));
    for (file, want) in [
        (
            pairs,
            "header.kv_count needs 4097, over the limit max_kvs = 4096, at byte 16",
        ),
        (
            string,
            "kv.value needs 50331649, over the limit max_string_len = 50331648, at byte 37",
        ),
    ] {
        let path = scratch.file(&file.bytes());
        for options in [&[][..], &["--json"]] {
            let want = format!("error: {}: {want}\n", path.display());
            assert_eq!(stderr(info(options, &path)), want);
        }
    }
}

#[test]
fn errors_escape_names_from_the_file() {
    let scratch = Scratch::new("escape");
    let file = Gguf::default()
        .kv("k\u{1b}[2J\n\\n", U8, &[0])
        .kv("k\u{1b}[2J\n\\n", U8, &[0]);
    let err = stderr(info(&[], &scratch.file(&file.bytes())));
    assert!(
        err.ends_with("duplicate metadata key 'k\\u001b[2J\\n\\\\n'\n"),
        "{err}"
    );
}

/// macOS cannot store such a name, so there the lookup has to be what fails.
#[test]
fn a_path_that_is_not_utf8_works() {
    let scratch = Scratch::new("non-utf8");
    let path = scratch.0.join(OsString::from_vec(b"m\xff.gguf".to_vec()));
    match std::fs::write(&path, fixture().bytes()) {
        Ok(()) => assert_eq!(stdout(info(&[], &path)), TEXT),
        Err(_) => {
            let e = std::fs::File::open(&path).unwrap_err();
            let want = format!("error: opening {}: {e}\n", path.display());
            assert_eq!(stderr(info(&[], &path)), want);
        }
    }
}

#[test]
fn arguments_that_are_not_utf8_do_not_panic() {
    let bad = OsString::from_vec(b"--\xff".to_vec());
    let err = stderr(scribe(&[&bad]));
    assert!(err.starts_with("error: unknown command '--\u{fffd}'\n\nscribe: "));
    let err = stderr(scribe(&["info".as_ref(), bad.as_os_str()]));
    assert_eq!(
        err,
        format!("error: unknown option '--\u{fffd}'\n{USAGE}\n")
    );
    let err = stderr(scribe(&["dump-logits".as_ref(), bad.as_os_str()]));
    assert_eq!(err, "error: argument '--\u{fffd}' is not valid UTF-8\n");
    let version = format!("scribe {}\n", env!("CARGO_PKG_VERSION"));
    let out = scribe(&["--version".as_ref(), bad.as_os_str()]);
    assert_eq!(stdout(out), version);
}

/// Nobody can read this pipe from the start, so the first write fails.
#[test]
fn a_closed_pipe_ends_the_command_quietly() {
    let scratch = Scratch::new("pipe");
    let path = scratch.file(&fixture().bytes());
    let info: &OsStr = "info".as_ref();
    for args in [
        &[info, path.as_ref()][..],
        &[info, "--json".as_ref(), path.as_ref()],
        &["--help".as_ref()],
        &["--version".as_ref()],
        &[],
    ] {
        let (reader, writer) = std::io::pipe().unwrap();
        drop(reader);
        let out = Command::new(env!("CARGO_BIN_EXE_scribe"))
            .args(args)
            .stdout(writer)
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        assert_eq!(stdout(out.wait_with_output().unwrap()), "", "{args:?}");
    }
}

/// 1 TiB of tensor data in a sparse file. A command that reads it runs into
/// the limit of two CPU seconds.
#[test]
fn weights_are_not_read() {
    let scratch = Scratch::new("sparse");
    let file = Gguf::default().tensor("huge", T_F32, &[1 << 38], 1 << 40);
    let header = file.header();
    let path = scratch.file(&header);
    let handle = std::fs::File::options().write(true).open(&path).unwrap();
    handle.set_len(header.len() as u64 + (1 << 40)).unwrap();
    drop(handle);
    let out = Command::new("sh")
        .args(["-c", "ulimit -t 2 && exec \"$0\" info \"$1\""])
        .arg(env!("CARGO_BIN_EXE_scribe"))
        .arg(&path)
        .output()
        .unwrap();
    let out = stdout(out);
    assert!(
        out.contains("  huge  [274877906944]  f32   1099511627776       0\n"),
        "{out}"
    );
}

/// A key may be as long as the file. Padding every row to it would make the
/// output grow with the square of the file size.
#[test]
fn one_long_key_does_not_widen_every_row() {
    let scratch = Scratch::new("wide");
    let long = "k".repeat(100_000);
    let mut file = Gguf::default().kv(&long, U8, &[1]);
    for i in 0..100 {
        file = file.kv(&format!("key.{i}"), U8, &[0]);
    }
    let out = stdout(info(&[], &scratch.file(&file.bytes())));
    assert!(out.contains(&format!("\n  {long}  u8    1\n")));
    assert!(out.len() < 2 * long.len(), "{} bytes", out.len());
}

/// The compiled path can name another worktree that shares the target
/// directory, so use the one Cargo sets for this run.
fn repo_root() -> PathBuf {
    std::env::var_os("CARGO_MANIFEST_DIR")
        .map_or_else(|| env!("CARGO_MANIFEST_DIR").into(), PathBuf::from)
        .join("../..")
}

/// Compares the output for each CI model with its header card in
/// `crates/gguf/tests/golden/`, which was checked against gguf-py.
#[test]
#[ignore = "needs the CI models under models/ or $SCRIBE_MODELS"]
fn info_matches_the_ci_models() {
    let root = repo_root();
    let models =
        std::env::var_os("SCRIBE_MODELS").map_or_else(|| root.join("models"), PathBuf::from);
    for (stem, types) in [
        ("stories260K", "[('f32', 48)]"),
        ("stories15M-q8_0", "[('q8_0', 44), ('f32', 13)]"),
        ("SmolLM2-135M-Instruct-Q8_0", "[('q8_0', 211), ('f32', 61)]"),
        ("Qwen3-0.6B-Q8_0", "[('q8_0', 197), ('f32', 113)]"),
    ] {
        let path = models.join(format!("{stem}.gguf"));
        let card = root.join(format!("crates/gguf/tests/golden/{stem}.json"));
        python_reads(
            &stdout(info(&["--json"], &path)),
            &format!(
                r#"
card = json.load(open({card:?}, encoding="utf-8"))
def pick(rows, *keys):
    return [[row.get(k) for k in keys] for row in rows]
for key in ("version", "alignment", "tensor_data_offset"):
    assert doc[key] == card[key], key
tensor = ("name", "dims", "type", "offset")
assert pick(doc["tensors"], *tensor) == pick(card["tensors"], *tensor)
kind = ("key", "type", "elem", "len")
assert pick(doc["metadata"], *kind) == pick(card["metadata"], *kind)
for mine, theirs in zip(doc["metadata"], card["metadata"]):
    # A card stores floats as bits.
    if "f32" not in (mine["type"], mine.get("elem")):
        assert mine.get("value", mine.get("head")) == theirs.get("value", theirs.get("head")), mine
assert [(t["type"], t["tensors"]) for t in doc["types"]] == {types}, doc["types"]
"#
            ),
        );
        let text = stdout(info(&[], &path));
        if stem == "stories260K" {
            let want = root.join("crates/cli/tests/golden/stories260K.txt");
            assert_eq!(text, std::fs::read_to_string(want).unwrap());
        } else {
            assert!(text.contains("\n  type  tensors  "), "{stem}");
        }
    }
}
