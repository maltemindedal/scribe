//! The `scribe` command-line tool.
#![forbid(unsafe_code)]

mod dump_logits;

use std::process::ExitCode;

const HELP: &str = "\
scribe: a from-scratch LLM inference engine

Usage: scribe <COMMAND>

Commands:
  dump-logits <MODEL> --ids <IDS> --dump-dir <DIR>
                 Run an F32 llama model on token ids and write its logits
                 and activations for `compare`

Other commands are planned; see the roadmap at
https://github.com/maltemindedal/scribe/issues/1

Options:
  -h, --help     Print help
  -V, --version  Print version
";

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    let arg = args.next();
    match arg.as_deref() {
        None | Some("-h" | "--help") => {
            print!("{HELP}");
            ExitCode::SUCCESS
        }
        Some("-V" | "--version") => {
            println!("scribe {}", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        Some("dump-logits") => match dump_logits::run(args) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::FAILURE
            }
        },
        Some(other) => {
            eprintln!("error: unknown command '{other}'\n\n{HELP}");
            ExitCode::FAILURE
        }
    }
}
