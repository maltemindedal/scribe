//! Passes on the compiler and the target, which a crate cannot read itself.
//! A dump records them (`src/evidence.rs`).

use std::error::Error;
use std::process::Command;

fn main() -> Result<(), Box<dyn Error>> {
    let version = Command::new(std::env::var("RUSTC")?)
        .arg("--version")
        .output()?;
    if !version.status.success() {
        return Err("rustc --version failed".into());
    }
    let version = String::from_utf8(version.stdout)?;
    println!("cargo::rustc-env=BENCH_COMPILER={}", version.trim());
    println!("cargo::rustc-env=BENCH_TARGET={}", std::env::var("TARGET")?);
    // Cargo reruns this when the compiler changes.
    println!("cargo::rerun-if-changed=build.rs");
    Ok(())
}
