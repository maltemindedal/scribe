//! The files that say where a dump came from: what is written reads back, and
//! a directory that is incomplete or was changed afterwards is refused.

#![allow(
    clippy::unwrap_used,
    reason = "test code: a failed unwrap is the test failing"
)]

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use bench::dump::{self, Tensor};
use bench::evidence::{self, Evidence, Run};

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

const DIGEST: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

/// A complete dump of two positions.
fn dump() -> Scratch {
    static N: AtomicUsize = AtomicUsize::new(0);
    let n = N.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("scribe-evidence-{}-{n}", std::process::id()));
    let ne = [2, 2, 1, 1];
    let data = vec![1.0, 2.0, 3.0, 4.0];
    let t = Tensor { ne, data };
    dump::write(&dir, &[("l_out-0", &t), ("logits", &t)]).unwrap();
    let run = Run {
        ids: &[7, 9],
        model_sha256: DIGEST,
        architecture: "llama",
        mode: "scalar-f32",
        threads: 1,
    };
    evidence::write(&dir, &run).unwrap();
    Scratch(dir)
}

#[track_caller]
fn refused(dir: &Path, want: &str) {
    let got = evidence::read(dir).unwrap_err().to_string();
    assert!(got.contains(want), "{got}");
}

#[test]
fn what_is_written_reads_back() {
    let d = dump();
    let Evidence {
        info,
        ids,
        sums_sha256,
        dump,
    } = evidence::read(&d.0).unwrap();
    assert_eq!(ids, [7, 9]);
    assert_eq!(dump.entries.len(), 2);
    let sums = fs::read(d.0.join("SHA256SUMS")).unwrap();
    assert_eq!(sums_sha256, bench::sha256::of(&sums));
    let get = |key: &str| info.get(key).map(String::as_str);
    assert_eq!(get("engine"), Some("scribe"));
    assert_eq!(get("architecture"), Some("llama"));
    assert_eq!(get("mode"), Some("scalar-f32"));
    assert_eq!(get("model_sha256"), Some(DIGEST));
    assert_eq!(get("threads"), Some("1"));
    assert!(get("compiler").unwrap().starts_with("rustc 1."));
    let (arch, target) = (std::env::consts::ARCH, get("target").unwrap());
    assert!(target.starts_with(arch), "{target}");
    let isa = get("isa").unwrap();
    assert!(isa.starts_with(arch), "{isa}");
    let feature = if arch == "aarch64" { "+neon" } else { "+sse2" };
    assert!(isa.contains(feature), "{isa}");
}

/// `BUILD_INFO` as `tools/llama.cpp/run.sh` writes it.
#[test]
fn the_llama_cpp_build_info_is_read() {
    let d = dump();
    let text = "cmake_flags=-DA=ON -DB=OFF\nthreads=3\nsystem_info: n_threads = 3 | NEON = 1 |\n";
    fs::write(d.0.join("BUILD_INFO"), text).unwrap();
    evidence::write_sums(&d.0).unwrap();
    let info = evidence::read(&d.0).unwrap().info;
    assert_eq!(info["cmake_flags"], "-DA=ON -DB=OFF");
    assert_eq!(info["system_info"], "n_threads = 3 | NEON = 1 |");
}

#[test]
fn a_changed_file_does_not_match_its_checksum() {
    for file in ["l_out-0.f32", "index.tsv", "tokens.txt", "BUILD_INFO"] {
        let d = dump();
        let path = d.0.join(file);
        let mut bytes = fs::read(&path).unwrap();
        bytes[0] ^= 1;
        fs::write(&path, bytes).unwrap();
        refused(&d.0, &format!("{file} does not match SHA256SUMS"));
    }
}

#[test]
fn a_missing_file_is_refused() {
    for file in [
        "l_out-0.f32",
        "index.tsv",
        "tokens.txt",
        "BUILD_INFO",
        "SHA256SUMS",
    ] {
        let d = dump();
        fs::remove_file(d.0.join(file)).unwrap();
        refused(&d.0, &format!("{file}: "));
    }
}

#[test]
fn a_file_that_is_used_but_not_in_the_checksums_is_refused() {
    for file in ["l_out-0.f32", "index.tsv", "tokens.txt", "BUILD_INFO"] {
        let d = dump();
        let path = d.0.join("SHA256SUMS");
        let sums = fs::read_to_string(&path).unwrap();
        let rest: Vec<&str> = sums
            .lines()
            .filter(|l| !l.ends_with(&format!("  {file}")))
            .collect();
        assert_eq!(rest.len() + 1, sums.lines().count());
        fs::write(&path, rest.join("\n")).unwrap();
        refused(&d.0, &format!("SHA256SUMS does not list {file}"));
    }
}

#[test]
fn malformed_evidence_is_refused() {
    let line = format!("{DIGEST}  x");
    for (file, text, want) in [
        ("SHA256SUMS", "abc  x\n".to_owned(), "SHA256SUMS line 1: "),
        ("SHA256SUMS", format!("{DIGEST} x\n"), "SHA256SUMS line 1: "),
        (
            "SHA256SUMS",
            format!("{DIGEST}  ../x\n"),
            "SHA256SUMS line 1: ",
        ),
        (
            "SHA256SUMS",
            format!("{line}\n{line}\n"),
            "SHA256SUMS line 2: ",
        ),
        ("BUILD_INFO", "a=1\nb\n".to_owned(), "BUILD_INFO line 2: "),
        ("BUILD_INFO", "a=1\na=2\n".to_owned(), "BUILD_INFO line 2: "),
        ("tokens.txt", "7 x\n".to_owned(), "tokens.txt: `x` is not"),
        ("tokens.txt", "7 -1\n".to_owned(), "tokens.txt: `-1` is not"),
    ] {
        let d = dump();
        fs::write(d.0.join(file), text).unwrap();
        if file != "SHA256SUMS" {
            evidence::write_sums(&d.0).unwrap();
        }
        refused(&d.0, want);
    }
}
