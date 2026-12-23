//! Runs `scribe tokenize` as a process on small generated files.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "test code: a failed unwrap is the test failing"
)]

use std::ffi::{OsStr, OsString};
use std::fs;
use std::io::Write;
use std::os::unix::ffi::OsStringExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

#[path = "../../tokenizer/tests/support/mod.rs"]
mod support;

use support::{CONTROL, Header, Meta, UNUSED, USER_DEFINED, byte_alphabet};

const USAGE: &str = "usage: scribe tokenize <MODEL> [--ids|--pieces] [--add-special] \
[--parse-special] [--] [TEXT]";

/// A private directory, removed on drop.
struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

impl Scratch {
    fn new(tag: &str) -> Scratch {
        let name = format!("scribe-tokenize-{}-{tag}", std::process::id());
        let dir = std::env::temp_dir().join(name);
        fs::create_dir(&dir).unwrap();
        Scratch(dir)
    }

    fn file(&self, header: &Header) -> PathBuf {
        let path = self.0.join("model.gguf");
        fs::write(&path, header.encode()).unwrap();
        path
    }
}

/// The id of a byte is the byte. `Ġw` is 256, `ll` 257, and the special tokens
/// follow.
fn model() -> Header {
    let special = [
        ("<s>", CONTROL),
        ("<think>", USER_DEFINED),
        ("<\u{1b}[31m>", CONTROL),
        ("[PAD]", UNUSED),
    ];
    Header::bytes("qwen2", &["Ġ w", "l l"], &special)
        .set("bos_token_id", Meta::U32(258))
        .set("add_bos_token", Meta::Bool(true))
}

fn run(model: &Path, args: &[&str], stdin: &[u8]) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_scribe"))
        .arg("tokenize")
        .arg(model)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    // An error can end the command before it reads this.
    let _ = child.stdin.take().unwrap().write_all(stdin);
    child.wait_with_output().unwrap()
}

fn stdout(out: Output) -> String {
    assert!(out.status.success(), "{out:?}");
    assert!(out.stderr.is_empty(), "{out:?}");
    String::from_utf8(out.stdout).unwrap()
}

fn stderr(out: Output) -> String {
    assert_eq!(out.status.code(), Some(1), "{out:?}");
    assert!(out.stdout.is_empty(), "{out:?}");
    String::from_utf8(out.stderr).unwrap()
}

#[test]
fn ids_are_one_line_and_the_default() {
    let scratch = Scratch::new("ids");
    let path = scratch.file(&model());
    for args in [&["ll we"][..], &["--ids", "ll we"], &["ll we", "--ids"]] {
        assert_eq!(stdout(run(&path, args, b"")), "257,256,101\n", "{args:?}");
    }
    assert_eq!(stdout(run(&path, &[""], b"not read")), "\n");
}

#[test]
fn pieces_are_one_line_for_each_token() {
    let scratch = Scratch::new("pieces");
    let path = scratch.file(&model());
    assert_eq!(
        stdout(run(&path, &["--pieces", "ll we"], b"")),
        "257\t\"ll\"\n256\t\" w\"\n101\t\"e\"\n"
    );
    assert_eq!(stdout(run(&path, &["--pieces", ""], b"")), "");
}

/// A piece is not UTF-8 when the token ends inside a character.
#[test]
fn bytes_that_are_no_character_are_written_in_hex() {
    let scratch = Scratch::new("hex");
    let header = Header::bytes("qwen2", &["Ã ¥", "a Ã"], &[]);
    let path = scratch.file(&header);
    assert_eq!(
        stdout(run(&path, &["--pieces", "åä"], b"")),
        "256\t\"å\"\n195\t\"\\xc3\"\n164\t\"\\xa4\"\n"
    );
    let header = Header::bytes("qwen2", &["a Ã"], &[]);
    let path = scratch.file(&header);
    assert_eq!(
        stdout(run(&path, &["--pieces", "aå\\"], b"")),
        "256\t\"a\\xc3\"\n165\t\"\\xa5\"\n92\t\"\\\\\"\n"
    );
}

/// The text and the tokens of the file are both untrusted. The characters are
/// all those that `scribe info` escapes, and U+0301, which would change the
/// quote before it. The vocabulary has a token for each, so that it is not
/// written as single bytes.
#[test]
fn control_characters_do_not_reach_the_terminal() {
    let scratch = Scratch::new("control");
    let mut chars: Vec<char> = "\u{ad}\u{61c}\u{feff}\u{301}".chars().collect();
    chars.extend('\0'..='\u{1f}');
    chars.extend('\u{7f}'..='\u{9f}');
    chars.extend('\u{200b}'..='\u{200f}');
    chars.extend('\u{2028}'..='\u{202e}');
    chars.extend('\u{2060}'..='\u{206f}');

    let mut merges: Vec<String> = Vec::new();
    for c in &chars {
        let bytes = c.to_string().into_bytes();
        let mut left = String::new();
        for (i, byte) in bytes.into_iter().enumerate() {
            let right = byte_alphabet()[usize::from(byte)];
            let merge = format!("{left} {right}");
            if i > 0 && !merges.contains(&merge) {
                merges.push(merge);
            }
            left.push(right);
        }
    }
    let merges: Vec<&str> = merges.iter().map(|m| &**m).collect();
    let special = [("<\u{1b}[31m>", CONTROL)];
    let path = scratch.file(&Header::bytes("qwen2", &merges, &special));

    for &c in &chars {
        let out = stdout(run(&path, &["--pieces"], c.to_string().as_bytes()));
        let escaped = match c {
            '\0' => r"\0".to_owned(),
            '\t' => r"\t".to_owned(),
            '\n' => r"\n".to_owned(),
            '\r' => r"\r".to_owned(),
            _ => format!("\\u{{{:x}}}", u32::from(c)),
        };
        assert!(out.ends_with(&format!("\t\"{escaped}\"\n")), "{c:?}: {out}");
        assert_eq!(out.lines().count(), 1, "{c:?}: {out}");
    }
    let args = ["--pieces", "--parse-special", "<\u{1b}[31m>"];
    let out = stdout(run(&path, &args, b""));
    assert!(out.ends_with("\t\"<\\u{1b}[31m>\"\n"), "{out}");
    let out = stdout(run(&path, &["--pieces", "'\""], b""));
    assert_eq!(out, "39\t\"'\"\n34\t\"\\\"\"\n");
}

#[test]
fn the_special_token_flags_are_off_by_default() {
    let scratch = Scratch::new("special");
    let path = scratch.file(&model());
    for (args, want) in [
        (&["<s>"][..], "60,115,62\n"),
        (&["--parse-special", "<s>"], "258\n"),
        (&["--add-special", "<s>"], "258,60,115,62\n"),
        (&["<s>", "--add-special", "--parse-special"], "258,258\n"),
        (&["<think>"], "259\n"),
        (&["--add-special", ""], "258\n"),
    ] {
        assert_eq!(stdout(run(&path, args, b"")), want, "{args:?}");
    }
}

/// Without a text the command reads stdin, and every byte of it counts.
#[test]
fn stdin_is_the_text_with_its_last_newline() {
    let scratch = Scratch::new("stdin");
    let path = scratch.file(&model());
    for (text, want) in [
        ("ll we", "257,256,101\n"),
        ("ll we\n", "257,256,101,10\n"),
        ("\n\n", "10,10\n"),
        ("a\0b", "97,0,98\n"),
        ("", "\n"),
    ] {
        assert_eq!(stdout(run(&path, &[], text.as_bytes())), want, "{text:?}");
    }
}

#[test]
fn stdin_that_is_not_utf8_is_an_error() {
    let scratch = Scratch::new("bad-stdin");
    let path = scratch.file(&model());
    for (text, at) in [(&b"abc\xff"[..], 3), (b"\xf0\x9f\x8c", 0), (b"ab\xc3\n", 2)] {
        let want = format!("error: stdin is not valid UTF-8 at byte {at}\n");
        assert_eq!(stderr(run(&path, &[], text)), want);
    }
    // The model is read first, so that a wrong path is not found after the text.
    let missing = scratch.0.join("missing");
    let err = stderr(run(&missing, &[], b"\xff"));
    assert!(err.starts_with("error: opening "), "{err}");
}

#[test]
fn a_text_after_two_dashes_can_start_with_a_dash() {
    let scratch = Scratch::new("dashes");
    let path = scratch.file(&model());
    for (args, want) in [
        (&["--", "-1"][..], "45,49\n"),
        (&["--pieces", "--", "--"], "45\t\"-\"\n45\t\"-\"\n"),
        (&["--", "--ids"], "45,45,105,100,115\n"),
    ] {
        assert_eq!(stdout(run(&path, args, b"")), want, "{args:?}");
    }
    assert_eq!(stdout(run(&path, &["--"], b"a")), "97\n");
}

#[test]
fn bad_arguments_exit_1() {
    let path = Path::new("model.gguf");
    for (args, want) in [
        (&["a", "b"][..], "more than one text".to_owned()),
        (&["-1"], "unknown option '-1'".to_owned()),
        (
            &["-\u{1b}[31m\n"],
            r"unknown option '-\u{1b}[31m\n'".to_owned(),
        ),
        (
            &["--ids", "--pieces"],
            "--ids and --pieces exclude each other".to_owned(),
        ),
        (
            &["--pieces", "--ids"],
            "--ids and --pieces exclude each other".to_owned(),
        ),
        (&["--ids", "--ids"], "--ids is given twice".to_owned()),
        (
            &["--pieces", "a", "--pieces"],
            "--pieces is given twice".to_owned(),
        ),
        (
            &["--add-special", "--add-special"],
            "--add-special is given twice".to_owned(),
        ),
        (
            &["--parse-special", "--parse-special"],
            "--parse-special is given twice".to_owned(),
        ),
    ] {
        let err = stderr(run(path, args, b""));
        assert_eq!(err, format!("error: {want}\n{USAGE}\n"), "{args:?}");
    }
    let scribe = |args: &[&OsStr]| {
        let command = &mut Command::new(env!("CARGO_BIN_EXE_scribe"));
        command.args(args).stdin(Stdio::null()).output().unwrap()
    };
    let tokenize: &OsStr = "tokenize".as_ref();
    assert_eq!(stderr(scribe(&[tokenize])), format!("error: {USAGE}\n"));
    let bad = OsString::from_vec(b"a\xff".to_vec());
    assert_eq!(
        stderr(scribe(&[tokenize, path.as_ref(), &bad])),
        "error: the text is not valid UTF-8 at byte 1\n"
    );
}

#[test]
fn errors_from_the_file_are_escaped() {
    let scratch = Scratch::new("errors");
    let path = scratch.file(&Header::bytes("evil\u{1b}[2J\n", &[], &[]));
    assert_eq!(
        stderr(run(&path, &["a"], b"")),
        format!(
            "error: {}: pre-tokenizer `evil\\u{{1b}}[2J\\n` is not supported\n",
            path.display()
        )
    );
    // This error quotes the token itself, which must not be escaped again.
    let twice = [("e\u{1b}\"", CONTROL), ("e\u{1b}\"", CONTROL)];
    let path = scratch.file(&Header::bytes("qwen2", &[], &twice));
    assert_eq!(
        stderr(run(&path, &["a"], b"")),
        format!(
            "error: {}: tokens 256 and 257 are both \"e\\u{{1b}}\\\"\"\n",
            path.display()
        )
    );
    fs::write(&path, b"GGUF").unwrap();
    let err = stderr(run(&path, &["a"], b""));
    let want = format!("error: {}: invalid GGUF at byte ", path.display());
    assert!(err.starts_with(&want), "{err}");
    let err = stderr(run(&scratch.0.join("no\u{1b}"), &["a"], b""));
    assert!(err.contains("/no\\u{1b}: "), "{err}");
}

/// Nobody can read this pipe from the start, so the first write fails.
#[test]
fn a_closed_pipe_ends_the_command_quietly() {
    let scratch = Scratch::new("pipe");
    let path = scratch.file(&model());
    for format in ["--ids", "--pieces"] {
        let (reader, writer) = std::io::pipe().unwrap();
        drop(reader);
        let out = Command::new(env!("CARGO_BIN_EXE_scribe"))
            .args(["tokenize".as_ref(), path.as_os_str(), format.as_ref()])
            .arg("text")
            .stdout(writer)
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        assert_eq!(stdout(out.wait_with_output().unwrap()), "");
    }
}

/// 1 TiB of tensor data in a sparse file. A command that reads it runs into
/// the limit of two CPU seconds.
#[test]
fn weights_are_not_read() {
    let scratch = Scratch::new("sparse");
    let mut bytes = model().encode();
    bytes[8..16].copy_from_slice(&1u64.to_le_bytes());
    bytes.extend(4u64.to_le_bytes());
    bytes.extend(b"huge");
    bytes.extend(1u32.to_le_bytes());
    bytes.extend((1u64 << 38).to_le_bytes());
    bytes.extend(0u32.to_le_bytes());
    bytes.extend(0u64.to_le_bytes());
    let start = bytes.len().next_multiple_of(32) as u64;
    let path = scratch.0.join("model.gguf");
    fs::write(&path, bytes).unwrap();
    let file = fs::File::options().write(true).open(&path).unwrap();
    file.set_len(start + (1 << 40)).unwrap();
    drop(file);
    let out = Command::new("sh")
        .args(["-c", "ulimit -t 2 && exec \"$0\" tokenize \"$1\" a"])
        .arg(env!("CARGO_BIN_EXE_scribe"))
        .arg(&path)
        .output()
        .unwrap();
    assert_eq!(stdout(out), "97\n");
}
