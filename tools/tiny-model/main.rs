//! Writes the generated test model.
//!
//! Usage: cargo run --locked -p model --example tiny-model -- FILE
#![forbid(unsafe_code)]

use std::process::ExitCode;

mod tiny_model;

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    let (Some(path), None) = (args.next(), args.next()) else {
        eprintln!("usage: tiny-model FILE");
        return ExitCode::from(2);
    };
    let bytes = tiny_model::TinyModel::new().to_gguf();
    match std::fs::write(&path, &bytes) {
        Ok(()) => {
            println!("wrote {path} ({} bytes)", bytes.len());
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: {path}: {e}");
            ExitCode::FAILURE
        }
    }
}
