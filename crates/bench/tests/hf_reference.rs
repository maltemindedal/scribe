//! The reference that `tools/reference` writes, through `compare` and the gate.
//!
//! By default `dump_format.py` writes two small dumps, with the names, shapes
//! and evidence of a real one. Set `SCRIBE_HF_REFERENCE` to the directory that
//! `cargo xtask reference` fills to run the same controls on the real dumps.
//! The bounds are those of #23, which publishes the first profile with them.

#![allow(
    clippy::unwrap_used,
    reason = "test code: a failed unwrap is the test failing"
)]

use std::fs;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

use bench::accept::{self, Refusal, Report};
use bench::dump::Dump;
use bench::evidence::{self, Run};
use bench::profile::Profile;

/// Scribe's side runs the exported GGUF, which is another file than the checkpoint.
const GGUF_SHA256: &str = "9999999999999999999999999999999999999999999999999999999999999999";
const BOUNDS: &str = "bound.nmse = 1e-4\nbound.max_abs = 1e9\nbound.max_kld = 1e-2\n\
    bound.mean_kld = 1e-2\nbound.min_same_top = 100\nbound.near_tie = 1e-2\n";

/// Writes `<root>/<n>` for 1 and 17 positions, as `hf_dump.py` does.
const WRITE: &str = r#"
import array, sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, sys.argv[1])
from dump_format import DumpWriter, build_info, expected_shapes
config = dict(hidden_size=8, intermediate_size=12, head_dim=4, num_attention_heads=4,
              num_key_value_heads=2, num_hidden_layers=2, vocab_size=11)
info = build_info(transformers="5.27.1", torch="2.16.0", compiler="clang", system_info="cpu", threads=1,
                  model="tiny.safetensors", model_sha256="a" * 64, config_sha256="b" * 64,
                  dtype="float32", attn_implementation="eager")
for n in (1, 17):
    w = DumpWriter(Path(sys.argv[2], str(n)), expected_shapes(config, n))
    for seed, (name, ne) in enumerate(w.expected.items()):
        size = ne[0] * ne[1] * ne[2] * ne[3]
        values = array.array("f", [((i * 37 + seed) % 101 - 50) / 8 for i in range(size)])
        w.add(name, ne, values.tobytes())
    w.finish(range(3, 3 + n), info)
"#;

/// The compiled path can name another worktree that shares the target
/// directory, so use the one Cargo sets for this run.
fn tools() -> PathBuf {
    std::env::var_os("CARGO_MANIFEST_DIR")
        .map_or_else(|| env!("CARGO_MANIFEST_DIR").into(), PathBuf::from)
        .join("../../tools/reference")
}

#[track_caller]
fn succeeds(output: Output) -> String {
    assert!(output.status.success(), "{output:?}");
    String::from_utf8(output.stdout).unwrap()
}

/// A reference, and a private directory for the other side. `test/<n>` starts
/// as the results of a Scribe that agrees with the reference exactly.
struct Pair {
    scratch: PathBuf,
    reference: PathBuf,
    cases: Vec<usize>,
}

impl Drop for Pair {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.scratch);
    }
}

impl Pair {
    /// With every case of the reference.
    fn all() -> Pair {
        static N: AtomicUsize = AtomicUsize::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let name = format!("scribe-hf-reference-{}-{n}", std::process::id());
        let scratch = std::env::temp_dir().join(name);
        fs::create_dir(&scratch).unwrap();
        let reference = match std::env::var_os("SCRIBE_HF_REFERENCE") {
            Some(dir) => PathBuf::from(dir),
            None => {
                let dir = scratch.join("reference");
                let mut python = Command::new("python3");
                python.args(["-I", "-c", WRITE]).arg(tools()).arg(&dir);
                succeeds(python.output().unwrap());
                dir
            }
        };
        let mut cases: Vec<usize> = fs::read_dir(&reference)
            .unwrap()
            .filter_map(|e| e.unwrap().file_name().to_str()?.parse().ok())
            .collect();
        cases.sort();
        let pair = Pair {
            scratch,
            reference,
            cases,
        };
        assert!(pair.cases.starts_with(&[1, 17]), "{:?}", pair.cases);
        pair
    }

    /// With 1 and 17 positions, for the controls that a longer run repeats.
    fn short() -> Pair {
        let mut pair = Pair::all();
        pair.cases.truncate(2);
        pair
    }

    fn test(&self) -> PathBuf {
        self.scratch.join("test")
    }

    fn write_test(&self) {
        for n in &self.cases {
            let (from, to) = (
                self.reference.join(n.to_string()),
                self.test().join(n.to_string()),
            );
            fs::create_dir_all(&to).unwrap();
            fs::copy(from.join("index.tsv"), to.join("index.tsv")).unwrap();
            for entry in Dump::open(&from).unwrap().entries {
                let from = fs::canonicalize(from.join(&entry.file)).unwrap();
                symlink(from, to.join(&entry.file)).unwrap();
            }
            let ids = fs::read_to_string(from.join("tokens.txt")).unwrap();
            let ids: Vec<u32> = ids.split(' ').map(|w| w.trim().parse().unwrap()).collect();
            let run = Run {
                ids: &ids,
                model_sha256: GGUF_SHA256,
                architecture: "qwen3",
                mode: "scalar-f32",
                threads: 1,
            };
            evidence::write(&to, &run).unwrap();
        }
    }

    /// Multiplies every value of one tensor of the test dump by `1 + rel`.
    fn scale(&self, n: usize, tensor: &str, rel: f32) {
        let dir = self.test().join(n.to_string());
        let path = dir.join(format!("{tensor}.f32"));
        let values = Dump::open(&dir).unwrap().read(tensor).unwrap().data;
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|v| (v * (1.0 + rel)).to_le_bytes())
            .collect();
        // The path is a link to the reference.
        fs::remove_file(&path).unwrap();
        fs::write(path, bytes).unwrap();
        evidence::write_sums(&dir).unwrap();
    }

    fn info(&self, key: &str) -> String {
        let path = self.reference.join("1/BUILD_INFO");
        let text = fs::read_to_string(path).unwrap();
        let line = text.lines().find_map(|l| l.strip_prefix(key));
        line.unwrap().strip_prefix('=').unwrap().to_owned()
    }

    /// The profile that this reference is made for, from its own files.
    fn profile(&self) -> Profile {
        let mut text = format!(
            "format = 2\nprofile = hf\nversion = 1\ntest.engine = scribe\n\
             test.architecture = qwen3\ntest.mode = scalar-f32\n\
             test.model_sha256 = {GGUF_SHA256}\n{BOUNDS}"
        );
        for key in [
            "engine",
            "transformers",
            "torch",
            "dtype",
            "attn_implementation",
            "model_sha256",
            "config_sha256",
        ] {
            text.push_str(&format!("reference.{key} = {}\n", self.info(key)));
        }
        for n in &self.cases {
            let sums = fs::read(self.reference.join(format!("{n}/SHA256SUMS"))).unwrap();
            text.push_str(&format!("case.{n} = {}\n", bench::sha256::of(&sums)));
        }
        for entry in Dump::open(self.reference.join("17")).unwrap().entries {
            let [width, heads, ..] = entry.ne;
            let dims = match entry.ne[2] {
                17 => format!("{width},{heads}"),
                _ => width.to_string(),
            };
            text.push_str(&format!("tensor.{} = f32 {dims}\n", entry.name));
        }
        Profile::parse(&text).unwrap()
    }

    fn accept(&self, profile: &Profile) -> Result<Report, Refusal> {
        accept::run(profile, &self.reference, &self.test())
    }

    /// The output of `compare` for one case, against itself or the test side.
    fn compare(&self, n: usize, test: &Path, args: &[&str]) -> String {
        let n = n.to_string();
        let mut compare = Command::new(env!("CARGO_BIN_EXE_compare"));
        compare.args([self.reference.join(&n), test.join(&n)]);
        succeeds(compare.args(args).output().unwrap())
    }
}

/// The name, NMSE and band of every tensor that `compare` printed. They come
/// after two lines of heading and before the logits.
fn nmse(report: &str) -> Vec<(&str, f64, String)> {
    let lines = report.lines().skip(2);
    lines
        .take_while(|line| !line.starts_with("logits:"))
        .map(|line| {
            let words: Vec<&str> = line.split_whitespace().collect();
            (words[0], words[2].parse().unwrap(), words[3..].join(" "))
        })
        .collect()
}

#[test]
fn the_python_tools_pass_their_own_tests() {
    let mut python = Command::new("python3");
    python.arg("-I").arg(tools().join("test_reference.py"));
    succeeds(python.output().unwrap());
}

#[test]
fn a_dump_compared_with_itself_has_an_nmse_of_0() {
    let pair = Pair::all();
    for &n in &pair.cases {
        let exact = ["--max-kld", "0", "--min-same-top", "100"];
        let report = pair.compare(n, &pair.reference, &exact);
        let tensors = nmse(&report);
        let entries = Dump::open(pair.reference.join(n.to_string())).unwrap();
        // `logits` has a line of its own.
        assert_eq!(tensors.len() + 1, entries.entries.len());
        for (name, nmse, _) in tensors {
            assert_eq!(nmse, 0.0, "{n}: {name}");
        }
    }
}

/// A relative change of 1e-3 is an NMSE of 1e-6, which is the edge between two
/// bands. So the changes on both sides of it show the bands.
#[test]
fn one_changed_tensor_is_reported_in_its_band() {
    for (rel, want, band) in [
        (5e-4, 2.5e-7, "essentially identical (< 1e-6)"),
        (1e-3, 1e-6, ""),
        (2e-3, 4e-6, "excellent (< 1e-4)"),
        (2e-2, 4e-4, "very good (< 1e-3)"),
    ] {
        let pair = Pair::short();
        pair.write_test();
        pair.scale(17, "l_out-1", rel);
        let report = pair.compare(17, &pair.test(), &[]);
        for (name, nmse, got) in nmse(&report) {
            if name == "l_out-1" {
                assert!((nmse / want - 1.0).abs() < 0.01, "{rel}: {nmse}");
                assert!(got.starts_with(band), "{rel}: {got}");
            } else {
                assert_eq!(nmse, 0.0, "{name}");
            }
        }
    }
}

#[test]
fn equal_results_are_accepted() {
    let pair = Pair::all();
    pair.write_test();
    let report = pair.accept(&pair.profile()).unwrap();
    println!("{report}");
    assert_eq!(report.failure, None);
}

#[test]
fn a_change_above_the_bound_fails_where_it_is() {
    let pair = Pair::short();
    pair.write_test();
    let profile = pair.profile();
    // NMSE 2.5e-5.
    pair.scale(17, "Qcur-1", 5e-3);
    assert_eq!(pair.accept(&profile).unwrap().failure, None);
    // On top of that, NMSE 6.3e-4.
    pair.scale(17, "Qcur-1", 2e-2);
    let failure = pair.accept(&profile).unwrap().failure.unwrap();
    let at = (failure.case, failure.tensor.as_str(), failure.layer);
    assert_eq!((at, failure.metric), ((17, "Qcur-1", Some(1)), "nmse"));
}

/// Each is refused, so nothing is scored: the profile fixes what was run.
#[test]
fn another_checkpoint_config_or_token_sequence_is_refused_before_scoring() {
    let pair = Pair::short();
    pair.write_test();
    let other = "7".repeat(64);
    for key in ["model_sha256", "config_sha256"] {
        let mut profile = pair.profile();
        for (k, value) in &mut profile.reference {
            if k == key {
                value.clone_from(&other);
            }
        }
        let refusal = pair.accept(&profile).unwrap_err();
        assert_eq!((refusal.case, refusal.side), (1, "reference"));
        let want = format!("{key} is `{}`, not `{other}`", pair.info(key));
        assert_eq!(refusal.reason, want);
    }

    let mut profile = pair.profile();
    for (k, value) in &mut profile.test {
        if k == "model_sha256" {
            value.clone_from(&other);
        }
    }
    let refusal = pair.accept(&profile).unwrap_err();
    assert_eq!((refusal.case, refusal.side), (1, "test"));

    // The right number of ids and correct checksums, but one other id.
    let dir = pair.test().join("17");
    let ids = fs::read_to_string(dir.join("tokens.txt")).unwrap();
    let (rest, last) = ids.trim().rsplit_once(' ').unwrap();
    fs::write(dir.join("tokens.txt"), format!("{rest} 0\n")).unwrap();
    evidence::write_sums(&dir).unwrap();
    let refusal = pair.accept(&pair.profile()).unwrap_err();
    assert_eq!((refusal.case, refusal.side), (17, "test"));
    let want = format!("token id 16 is 0, the reference ran {last}");
    assert_eq!(refusal.reason, want);
}
