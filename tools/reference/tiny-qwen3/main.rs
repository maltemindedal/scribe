//! Writes the generated Qwen3 test model.
//!
//! Usage: cargo run --locked -p model --example tiny-qwen3 -- FILE
#![forbid(unsafe_code)]

use std::process::ExitCode;

#[path = "../../tiny-model/tiny_model.rs"]
mod tiny_model;
mod tiny_qwen3;

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    let (Some(path), None) = (args.next(), args.next()) else {
        eprintln!("usage: tiny-qwen3 FILE");
        return ExitCode::from(2);
    };
    let bytes = tiny_qwen3::tiny_qwen3().to_gguf();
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
