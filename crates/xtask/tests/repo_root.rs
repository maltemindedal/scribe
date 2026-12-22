//! Worktrees that share a Cargo target directory also share the xtask
//! program, so the checkout it reads is decided when it runs. These tests run
//! one program against a second checkout.

#![allow(
    clippy::unwrap_used,
    reason = "test code: a failed unwrap is the test failing"
)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// A checkout with one documentation error, removed on drop.
struct Checkout(PathBuf);

impl Checkout {
    fn new(name: &str) -> Self {
        let root = std::env::temp_dir().join(format!("xtask-root-{name}-{}", std::process::id()));
        for (path, text) in [
            ("crates/xtask/Cargo.toml", "[package]\nname = \"xtask\"\n"),
            ("crates/mapfile/src/lib.rs", "//! x\n"),
            (
                "docs/wrong.md",
                "On Linux, `MAP_POPULATE` prefaults the file.\n",
            ),
        ] {
            let file = root.join(path);
            fs::create_dir_all(file.parent().unwrap()).unwrap();
            fs::write(file, text).unwrap();
        }
        Self(root)
    }
}

impl Drop for Checkout {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Runs the program as Cargo would from the package at `manifest_dir`, with
/// no `curl` on the path.
fn xtask(manifest_dir: Option<&Path>, args: &[&str]) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_xtask"));
    command
        .args(args)
        .env("PATH", "")
        .env_remove("SCRIBE_MODELS")
        .env_remove("CARGO_MANIFEST_DIR");
    if let Some(dir) = manifest_dir {
        command.env("CARGO_MANIFEST_DIR", dir);
    }
    command.output().unwrap()
}

#[test]
fn docs_check_reads_the_checkout_cargo_runs_from() {
    let other = Checkout::new("docs");
    let output = xtask(Some(&other.0.join("crates/xtask")), &["docs-check"]);
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert_eq!(output.status.code(), Some(1), "{stderr}");
    assert!(stderr.contains("docs/wrong.md:1: "), "{stderr}");
}

#[test]
fn models_fetch_fills_the_checkout_cargo_runs_from() {
    let other = Checkout::new("models");
    let output = xtask(Some(&other.0.join("crates/xtask")), &["models", "fetch"]);
    // There is no curl, so the fetch fails after it has made the directory.
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    assert!(other.0.join("models").is_dir(), "{output:?}");
}

/// A program started directly has no variable. One started by another
/// package's program inherits the variable of that package, which must count
/// as none. The compiled root itself is not checked: with a shared target
/// directory, this test and the program can come from different worktrees.
#[test]
fn a_variable_that_leads_to_no_checkout_is_ignored() {
    let other = Checkout::new("foreign");
    // Two levels up from here is `docs/` and the error, but not a checkout.
    let foreign = other.0.join("docs/some/package");
    fs::create_dir_all(&foreign).unwrap();
    let unset = xtask(None, &["docs-check"]);
    assert_eq!(xtask(Some(&foreign), &["docs-check"]), unset);
    let docs = other.0.join("docs");
    assert_ne!(xtask(None, &["docs-check", docs.to_str().unwrap()]), unset);
}
