//! The `scribe` command-line tool.
#![forbid(unsafe_code)]

mod dump_logits;
mod info;
mod tokenize;

use std::error::Error;
use std::ffi::OsString;
use std::io::{self, ErrorKind, Write};
use std::process::ExitCode;

const HELP: &str = "\
scribe: a from-scratch LLM inference engine

Usage: scribe <COMMAND>

Commands:
  dump-logits <MODEL> --ids <IDS> [--all-positions] [--dump-dir <DIR>]
                 Run a llama or qwen3 model on token ids, print its top
                 tokens, and write logits and activations for `compare`
  info [--json] <FILE>
                 Print the metadata and tensor table of a GGUF file
  tokenize <MODEL> [--ids|--pieces] [--add-special] [--parse-special]
           [--] [TEXT]
                 Print the token ids of a text, or of stdin

Other commands are planned; see the roadmap at
https://github.com/maltemindedal/scribe/issues/1

Options:
  -h, --help     Print help
  -V, --version  Print version
";

fn main() -> ExitCode {
    // `args_os`, because `args` panics on an argument that is not UTF-8.
    let mut args = std::env::args_os().skip(1);
    let Some(command) = args.next() else {
        return exit(print(HELP));
    };
    let result = match command.to_str() {
        Some("-h" | "--help") => print(HELP),
        Some("-V" | "--version") => print(concat!("scribe ", env!("CARGO_PKG_VERSION"), "\n")),
        Some("dump-logits") => utf8(args).and_then(|args| dump_logits::run(args.into_iter())),
        Some("info") => info::run(args),
        Some("tokenize") => tokenize::run(args),
        _ => Err(format!("unknown command '{}'\n\n{HELP}", command.display()).into()),
    };
    exit(result)
}

fn exit(result: Result<(), Box<dyn Error>>) -> ExitCode {
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            // `eprintln!` would panic when nobody reads stderr.
            let _ = writeln!(io::stderr(), "error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn print(text: &str) -> Result<(), Box<dyn Error>> {
    let mut out = io::stdout().lock();
    let written = out.write_all(text.as_bytes()).and_then(|()| out.flush());
    Ok(finish(written)?)
}

/// A reader that has seen enough, such as `head`, is not a failure.
fn finish(written: io::Result<()>) -> Result<(), String> {
    match written {
        Err(e) if e.kind() == ErrorKind::BrokenPipe => Ok(()),
        written => written.map_err(|e| format!("writing the output: {e}")),
    }
}

fn utf8(args: impl Iterator<Item = OsString>) -> Result<Vec<String>, Box<dyn Error>> {
    args.map(|arg| {
        arg.into_string()
            .map_err(|arg| format!("argument '{}' is not valid UTF-8", arg.display()).into())
    })
    .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_broken_pipe_is_not_an_error() {
        assert_eq!(finish(Ok(())), Ok(()));
        assert_eq!(finish(Err(ErrorKind::BrokenPipe.into())), Ok(()));
        let full = finish(Err(ErrorKind::StorageFull.into()));
        assert_eq!(full, Err("writing the output: no storage space".to_owned()));
    }
}
