//! `scribe tokenize`: print the token ids of a text, or what each token stands
//! for.
//!
//! The text and the file are untrusted. What either puts into a line goes
//! through [`escape`], so it cannot send control sequences to the terminal.

use std::error::Error;
use std::ffi::OsString;
use std::io::{self, Read};
use std::path::{Path, PathBuf};

use gguf::{ErrorKind, GgufHeader};
use tokenizer::Tokenizer;

const USAGE: &str = "usage: scribe tokenize <MODEL> [--ids|--pieces] [--add-special] \
[--parse-special] [--] [TEXT]";

/// What [`escape`] keeps in an error message. Some messages quote and escape a
/// text of the file themselves.
const IN_MESSAGE: &str = "'\"\\";

struct Args {
    model: PathBuf,
    /// `None` reads stdin.
    text: Option<String>,
    pieces: bool,
    add_special: bool,
    parse_special: bool,
}

fn parse(args: impl Iterator<Item = OsString>) -> Result<Args, String> {
    const OPTIONS: [&str; 4] = ["--ids", "--pieces", "--add-special", "--parse-special"];
    let mut given = [false; 4];
    let (mut model, mut text, mut options_end) = (None, None::<OsString>, false);
    for arg in args {
        if options_end || !arg.as_encoded_bytes().starts_with(b"-") {
            let slot = match model {
                None => &mut model,
                Some(_) => &mut text,
            };
            if slot.replace(arg).is_some() {
                return Err(format!("more than one text\n{USAGE}"));
            }
        } else if arg == "--" {
            options_end = true;
        } else if let Some(i) = OPTIONS.iter().position(|option| arg == *option) {
            if std::mem::replace(&mut given[i], true) {
                return Err(format!("{} is given twice\n{USAGE}", OPTIONS[i]));
            }
        } else {
            let arg = escape(&arg.display().to_string(), IN_MESSAGE);
            return Err(format!("unknown option '{arg}'\n{USAGE}"));
        }
    }
    let [ids, pieces, add_special, parse_special] = given;
    if ids && pieces {
        return Err(format!("--ids and --pieces exclude each other\n{USAGE}"));
    }
    let text = text.map(|text| utf8("the text", text.into_encoded_bytes()));
    Ok(Args {
        model: model.ok_or(USAGE)?.into(),
        text: text.transpose()?,
        pieces,
        add_special,
        parse_special,
    })
}

pub fn run(args: impl Iterator<Item = OsString>) -> Result<(), Box<dyn Error>> {
    let args = parse(args)?;
    // Before the text, so that a wrong path does not first wait for stdin.
    let tokenizer = load(&args.model)?;
    let text = match args.text {
        Some(text) => text,
        None => {
            let mut bytes = Vec::new();
            let read = io::stdin().lock().read_to_end(&mut bytes);
            read.map_err(|e| format!("reading stdin: {e}"))?;
            utf8("stdin", bytes)?
        }
    };
    let ids = tokenizer.encode(&text, args.add_special, args.parse_special);
    let mut out = String::new();
    if args.pieces {
        for id in ids {
            let piece = piece(&tokenizer.decode(&[id])?);
            out.push_str(&format!("{id}\t\"{piece}\"\n"));
        }
    } else {
        let ids: Vec<String> = ids.iter().map(u32::to_string).collect();
        out.push_str(&ids.join(","));
        out.push('\n');
    }
    crate::print(&out)
}

/// Reads the header only. The names in an error can come from the file.
fn load(path: &Path) -> Result<Tokenizer, String> {
    let in_file = |e: &dyn Error| escape(&format!("{}: {e}", path.display()), IN_MESSAGE);
    let error = |e: gguf::Error| match &e.kind {
        // This has the path already.
        ErrorKind::Io { message } => escape(message, IN_MESSAGE),
        _ => in_file(&e),
    };
    let file = GgufHeader::open(path).map_err(error)?;
    let gguf = file.parsed().map_err(error)?;
    Tokenizer::from_gguf(&gguf).map_err(|e| in_file(&e))
}

fn utf8(what: &str, bytes: Vec<u8>) -> Result<String, String> {
    String::from_utf8(bytes).map_err(|e| {
        let at = e.utf8_error().valid_up_to();
        format!("{what} is not valid UTF-8 at byte {at}")
    })
}

/// The bytes of a token as the inside of a Rust string literal. A token can
/// end inside a character, and such bytes are written as `\xNN`.
fn piece(bytes: &[u8]) -> String {
    let mut out = String::new();
    for chunk in bytes.utf8_chunks() {
        out.push_str(&escape(chunk.valid(), "'"));
        for byte in chunk.invalid() {
            out.push_str(&format!("\\x{byte:02x}"));
        }
    }
    out
}

/// Escapes as in a Rust string literal: backslashes, quotes, and every
/// character that is not printable, and most combining marks. The characters
/// of `keep` stay.
fn escape(text: &str, keep: &str) -> String {
    let mut out = String::new();
    for c in text.chars() {
        match keep.contains(c) {
            true => out.push(c),
            false => out.extend(c.escape_debug()),
        }
    }
    out
}
