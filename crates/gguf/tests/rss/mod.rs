//! Resident-set measurements shared by the three `resident*` tests.
//!
//! Each test is a program of its own. In one process, memory that one test
//! had freed could still count for the next.
//!
//! `verify.sh model-test` reads the `rss` line of each mode, and repeats the
//! `unavailable` lines, which name a check that this target cannot make.

use std::path::PathBuf;
use std::process::Command;

/// What a view of one tensor or a header may add to the resident set, on top
/// of the header itself.
pub const SLACK_KIB: u64 = 32 * 1024;

pub const MODEL: &str = "Qwen3-0.6B-Q8_0.gguf";

/// The compiled path can name another worktree that shares the target
/// directory, so use the one Cargo sets for this run.
fn repo_root() -> PathBuf {
    std::env::var_os("CARGO_MANIFEST_DIR")
        .map_or_else(|| env!("CARGO_MANIFEST_DIR").into(), PathBuf::from)
        .join("../..")
}

pub fn model_path() -> PathBuf {
    let dir = std::env::var_os("SCRIBE_MODELS")
        .map(PathBuf::from)
        .unwrap_or_else(|| repo_root().join("models"));
    dir.join(MODEL)
}

pub fn file_len() -> u64 {
    let path = model_path();
    std::fs::metadata(&path)
        .unwrap_or_else(|err| panic!("{}: {err}", path.display()))
        .len()
}

fn proc_kib(key: &str) -> Option<u64> {
    let text = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        if parts.next() == Some(key) {
            return parts.next()?.parse().ok();
        }
    }
    None
}

fn vmrss_kib() -> u64 {
    if let Some(kib) = proc_kib("VmRSS:") {
        return kib;
    }
    let out = Command::new("ps")
        .args(["-o", "rss=", "-p", &std::process::id().to_string()])
        .output()
        .unwrap_or_else(|err| panic!("ps: {err}"));
    let text = String::from_utf8_lossy(&out.stdout);
    text.trim()
        .parse()
        .unwrap_or_else(|_| panic!("ps rss {:?} status {}", text.trim(), out.status))
}

/// The resident set at one moment, in KiB.
#[derive(Clone, Copy)]
pub struct Rss {
    pub vm: u64,
    /// The part backed by files. Only `/proc` reports it.
    pub file: Option<u64>,
}

pub fn now() -> Rss {
    Rss {
        vm: vmrss_kib(),
        file: proc_kib("RssFile:"),
    }
}

/// How far the file-backed part grew, or `None` after saying that it is
/// unavailable.
pub fn file_growth(mode: &str, from: Rss, to: Rss) -> Option<u64> {
    match (from.file, to.file) {
        (Some(from), Some(to)) => Some(to.saturating_sub(from)),
        _ => {
            println!("unavailable mode={mode} check=rssfile: no RssFile in /proc/self/status");
            None
        }
    }
}

/// The line of `/proc/self/smaps` for the mapped model, `Some(None)` when it
/// is not mapped, or `None` after saying that this is unavailable.
pub fn mapping(mode: &str) -> Option<Option<String>> {
    let Ok(smaps) = std::fs::read_to_string("/proc/self/smaps") else {
        println!("unavailable mode={mode} check=mapping: no /proc/self/smaps");
        return None;
    };
    Some(
        smaps
            .lines()
            .find(|line| line.contains(MODEL))
            .map(str::to_owned),
    )
}

pub fn report(mode: &str, before: Rss, open: Rss, touch: Rss, file_kib: u64, header_kib: u64) {
    let show = |kib: Option<u64>| kib.map_or_else(|| "na".to_owned(), |n| n.to_string());
    println!(
        "rss mode={mode} vmrss_before_kib={} vmrss_after_open_kib={} vmrss_after_touch_kib={} rssfile_before_kib={} rssfile_after_open_kib={} rssfile_after_touch_kib={} file_kib={file_kib} header_kib={header_kib}",
        before.vm,
        open.vm,
        touch.vm,
        show(before.file),
        show(open.file),
        show(touch.file),
    );
}
