//! The committed tokenizer goldens are complete and consistent, and the check
//! for that can fail. Both parts are in Python beside the generator, so this
//! needs `python3`, without packages. It needs no llama.cpp and no model:
//! `gen_golden.py --check` compares the ids with llama.cpp (docs/tokenizer.md).

#![allow(clippy::panic, reason = "test code: a panic is the test failing")]

use std::path::PathBuf;
use std::process::Command;

fn repo_root() -> PathBuf {
    std::env::var_os("CARGO_MANIFEST_DIR")
        .map_or_else(|| env!("CARGO_MANIFEST_DIR").into(), PathBuf::from)
        .join("../..")
}

fn run(script: &str) {
    // -E and -s keep the environment and the user's packages out of `import`.
    // -I would also drop the script's own directory, which holds the modules.
    let output = Command::new("python3")
        .args(["-E", "-s", "-B"])
        .arg(repo_root().join("tools/tokenizer").join(script))
        .output()
        .unwrap_or_else(|e| panic!("this test needs python3: {e}"));
    assert!(
        output.status.success(),
        "{script}:\n{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn committed_goldens_are_complete_and_consistent() {
    run("check_golden.py");
}

/// `gen_unicode.py --check` compares the table with llama.cpp's.
#[test]
fn the_character_table_generator_refuses_another_table() {
    run("test_gen_unicode.py");
}

#[test]
fn a_changed_golden_fails_the_checks() {
    run("test_golden.py");
}
