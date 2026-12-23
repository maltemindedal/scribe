#![forbid(unsafe_code)]

use std::fs::File;
use std::io::{Read, Seek, Write};
use std::process::ExitCode;

use gguf::{GgufHeader, Limits, card};

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let cmd = args.next();
    let path = args.next();
    if args.next().is_some() {
        return Err(usage().into());
    }
    match (cmd.as_deref(), path) {
        (Some("accept"), None) => accept(),
        (Some("dump"), Some(path)) => dump(&path),
        (Some("header"), Some(path)) => header(&path),
        _ => Err(usage().into()),
    }
}

fn usage() -> &'static str {
    "usage: gguf-card dump <file> | gguf-card header <file> | gguf-card accept"
}

fn dump(path: &str) -> Result<(), Box<dyn std::error::Error>> {
    let json = card::to_json(&GgufHeader::open(path)?.parsed()?)?;
    let mut stdout = std::io::stdout().lock();
    stdout.write_all(json.as_bytes())?;
    stdout.flush()?;
    Ok(())
}

fn accept() -> Result<(), Box<dyn std::error::Error>> {
    // One byte over the limit is enough for the error.
    let max = Limits::default().max_header_len;
    let mut bytes = Vec::new();
    std::io::stdin()
        .lock()
        .take(max.saturating_add(1))
        .read_to_end(&mut bytes)?;
    let json = card::json_from_witness(&bytes)?;
    let mut stdout = std::io::stdout().lock();
    stdout.write_all(json.as_bytes())?;
    stdout.flush()?;
    Ok(())
}

fn header(path: &str) -> Result<(), Box<dyn std::error::Error>> {
    let mut file = File::open(path)?;
    let meta = file.metadata()?;
    // As in `GgufHeader::open`. A pipe has no length and cannot be rewound.
    if !meta.is_file() {
        return Err(format!("opening {path}: not a regular file").into());
    }
    let header = GgufHeader::from_reader(&file, meta.len(), Limits::default())?;
    let end = header.parsed()?.tensor_data_offset();
    // Again from the start, because the padding was not read.
    file.rewind()?;
    let mut stdout = std::io::stdout().lock();
    if std::io::copy(&mut file.take(end), &mut stdout)? != end {
        return Err("the file was cut while it was read".into());
    }
    stdout.flush()?;
    Ok(())
}
