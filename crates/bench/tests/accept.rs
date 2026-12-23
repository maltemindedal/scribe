//! The gate: every metric passes on its bound and fails past it, and evidence
//! that is not what the profile asks for is refused before anything is scored.

#![allow(
    clippy::unwrap_used,
    reason = "test code: a failed unwrap is the test failing"
)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

use bench::accept::{self, Failure, Report};
use bench::dump::{self, Tensor};
use bench::evidence::{self, Run};
use bench::kld::perturb;
use bench::profile::{Expected, Profile};

const DIGEST: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const OTHER: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
const CASES: [usize; 2] = [2, 3];
const REFERENCE_INFO: &str = "llama_cpp_commit=abc\ncompiler=clang\nhost=Linux x86_64\n\
    model_sha256=aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\nthreads=3\n\
    llama_args=-t 3 -nr -ctk f32 -ctv f32 -fa off\nsystem_info: AVX2 = 1\n";

/// `reference/<n>` and `test/<n>`, with the same tensors in both.
struct Pair(PathBuf);

impl Drop for Pair {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn scratch() -> Pair {
    static N: AtomicUsize = AtomicUsize::new(0);
    let n = N.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("scribe-accept-{}-{n}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    Pair(dir)
}

fn ids(positions: usize) -> Vec<u32> {
    (0..positions as u32).map(|i| 10 + i).collect()
}

fn run(ids: &[u32]) -> Run<'_> {
    Run {
        ids,
        model_sha256: DIGEST,
        architecture: "llama",
        mode: "scalar-f32",
        threads: 1,
    }
}

fn write(dir: &Path, tensors: &[(&str, &Tensor)], positions: usize) {
    dump::write(dir, tensors).unwrap();
    evidence::write(dir, &run(&ids(positions))).unwrap();
}

impl Pair {
    fn new() -> Pair {
        let pair = scratch();
        for n in CASES {
            // Each row is [1, 2, 2, 4], whose squares add up to 25.
            let act = Tensor {
                ne: [4, n, 1, 1],
                data: [1.0, 2.0, 2.0, 4.0].repeat(n),
            };
            let logits = Tensor {
                ne: [2, n, 1, 1],
                data: [0.0, 3f32.ln()].repeat(n),
            };
            let tensors = [("l_out-0", &act), ("l_out-1", &act), ("logits", &logits)];
            for side in ["reference", "test"] {
                write(&pair.side(side, n), &tensors, n);
            }
            pair.edit("reference", n, "BUILD_INFO", |_| REFERENCE_INFO.to_owned());
        }
        pair
    }

    fn side(&self, side: &str, n: usize) -> PathBuf {
        self.0.join(side).join(n.to_string())
    }

    /// Rewrites a file and the checksums, so that only the content is wrong.
    fn edit(&self, side: &str, n: usize, file: &str, change: impl Fn(&str) -> String) {
        let dir = self.side(side, n);
        let old = fs::read_to_string(dir.join(file)).unwrap();
        let new = change(&old);
        assert_ne!(old, new, "{file} did not change");
        fs::write(dir.join(file), new).unwrap();
        evidence::write_sums(&dir).unwrap();
    }

    /// Sets one row of a tensor of the test dump.
    fn set_row(&self, n: usize, tensor: &str, position: usize, row: &[f32]) {
        let dir = self.side("test", n);
        let path = dir.join(format!("{tensor}.f32"));
        let mut bytes = fs::read(&path).unwrap();
        let row: Vec<u8> = row.iter().flat_map(|v| v.to_le_bytes()).collect();
        bytes[position * row.len()..][..row.len()].copy_from_slice(&row);
        fs::write(path, bytes).unwrap();
        evidence::write_sums(&dir).unwrap();
    }

    /// The profile of this pair, with bounds that nothing breaks except those
    /// in `bounds`.
    fn profile(&self, bounds: &[(&str, &str)]) -> Profile {
        let mut text = format!(
            "format = 1\nprofile = synthetic\nversion = 1\n\
             reference.llama_cpp_commit = abc\n\
             reference.llama_args = -t 3 -nr -ctk f32 -ctv f32 -fa off\n\
             reference.model_sha256 = {DIGEST}\n\
             test.engine = scribe\ntest.architecture = llama\ntest.mode = scalar-f32\n\
             test.model_sha256 = {DIGEST}\n\
             tensor.l_out-0 = f32 4\ntensor.l_out-1 = f32 4\ntensor.logits = f32 2\n"
        );
        for n in CASES {
            let sums = fs::read(self.side("reference", n).join("SHA256SUMS"));
            let digest = sums.map_or(OTHER.to_owned(), |s| bench::sha256::of(&s));
            text.push_str(&format!("case.{n} = {digest}\n"));
        }
        for (metric, loose) in [
            ("nmse", "1e9"),
            ("max_abs", "1e9"),
            ("max_kld", "1e9"),
            ("mean_kld", "1e9"),
            ("min_same_top", "0"),
        ] {
            let given = bounds.iter().find(|(m, _)| *m == metric);
            let value = given.map_or(loose, |(_, v)| v);
            text.push_str(&format!("bound.{metric} = {value}\n"));
        }
        Profile::parse(&text).unwrap()
    }

    fn accept(&self, bounds: &[(&str, &str)]) -> Report {
        self.try_accept(&self.profile(bounds)).unwrap()
    }

    fn try_accept(&self, profile: &Profile) -> Result<Report, String> {
        accept::run(profile, &self.0.join("reference"), &self.0.join("test"))
            .map_err(|e| e.to_string())
    }

    #[track_caller]
    fn refused(&self, want: &str) {
        let got = self.try_accept(&self.profile(&[])).unwrap_err();
        assert!(got.contains(want), "{got}\nwant {want}");
    }
}

const STRICT: &[(&str, &str)] = &[
    ("nmse", "0"),
    ("max_abs", "0"),
    ("max_kld", "0"),
    ("mean_kld", "0"),
    ("min_same_top", "100"),
];

#[test]
fn identical_results_pass_with_the_strictest_bounds() {
    let report = Pair::new().accept(STRICT);
    assert_eq!(report.failure, None);
    let text = report.to_string();
    for want in [
        "case 2: reference: compiler=clang host=Linux x86_64 system_info=AVX2 = 1 threads=3",
        "case 3: test: compiler=rustc ",
        " threads=1",
    ] {
        assert!(text.contains(want), "{text}");
    }
}

/// Each metric at 3 positions, on both sides of a value computed by hand.
#[test]
fn every_metric_passes_within_its_bound_and_fails_past_it() {
    // One element of [1, 2, 2, 4] is off by 0.5: NMSE 0.25 / 25.
    let act = ("l_out-1", 1, [1.0, 2.0, 2.0, 4.5]);
    // P = [0.25, 0.75] and Q = [0.5, 0.5] at one of three positions, so the
    // worst KLD is 0.130812 and the mean 0.043604.
    let logits = ("logits", 2, [0.0, 0.0]);
    for (metric, pass, fail, tensor, position) in [
        ("nmse", "0.01", "0.00999", "l_out-1", Some(1)),
        ("max_abs", "0.5", "0.499", "l_out-1", Some(1)),
        ("max_kld", "0.1309", "0.1308", "logits", Some(2)),
        ("mean_kld", "0.0437", "0.0436", "logits", None),
        ("min_same_top", "66.6", "66.7", "logits", Some(2)),
    ] {
        let pair = Pair::new();
        if tensor == "logits" {
            pair.set_row(3, logits.0, logits.1, &logits.2);
        } else {
            pair.set_row(3, act.0, act.1, &act.2);
        }
        assert_eq!(pair.accept(&[(metric, pass)]).failure, None, "{metric}");

        let failure = pair.accept(&[(metric, fail)]).failure.unwrap();
        let bound: f64 = fail.parse().unwrap();
        assert_eq!(
            failure,
            Failure {
                case: 3,
                tensor: tensor.to_owned(),
                layer: (tensor == "l_out-1").then_some(1),
                position,
                metric,
                measured: failure.measured,
                bound,
            }
        );
        let limit: f64 = pass.parse().unwrap();
        let (low, high) = if limit < bound {
            (limit, bound)
        } else {
            (bound, limit)
        };
        assert!((low..=high).contains(&failure.measured), "{failure}");
    }
}

#[test]
fn a_failure_names_the_layer_position_metric_value_and_bound() {
    let pair = Pair::new();
    pair.set_row(3, "l_out-1", 1, &[1.0, 2.0, 2.0, 4.5]);
    let report = pair.accept(&[("nmse", "1e-3")]);
    let want = "case 3, tensor l_out-1 (layer 1), position 1: nmse is 0.01, the bound is 0.001";
    assert_eq!(report.failure.as_ref().unwrap().to_string(), want);
    assert!(report.to_string().contains(want), "{report}");
}

#[test]
fn the_first_failure_is_the_earliest_in_the_computation() {
    let bad = [9.0, 9.0, 9.0, 9.0];
    let pair = Pair::new();
    let first = |pair: &Pair| {
        let f = pair.accept(&[("nmse", "0")]).failure.unwrap();
        (f.case, f.tensor, f.position)
    };
    pair.set_row(3, "l_out-1", 0, &bad);
    assert_eq!(first(&pair), (3, "l_out-1".into(), Some(0)));
    pair.set_row(3, "l_out-0", 2, &bad);
    assert_eq!(first(&pair), (3, "l_out-0".into(), Some(2)));
    pair.set_row(3, "l_out-0", 1, &bad);
    assert_eq!(first(&pair), (3, "l_out-0".into(), Some(1)));
    pair.set_row(2, "logits", 1, &[9.0, 0.0]);
    assert_eq!(first(&pair), (2, "logits".into(), Some(1)));
}

#[test]
fn a_build_info_value_other_than_the_profiles_is_refused() {
    for (side, key, wrong) in [
        ("reference", "llama_cpp_commit", "abd".to_owned()),
        ("reference", "model_sha256", OTHER.to_owned()),
        // The defaults of llama.cpp, which leave no trace in the arguments.
        ("reference", "llama_args", "-t 3 -nr".to_owned()),
        (
            "reference",
            "llama_args",
            "-t 3 -nr -ctk f16 -ctv f32 -fa off".to_owned(),
        ),
        ("test", "engine", "other".to_owned()),
        ("test", "architecture", "qwen3".to_owned()),
        ("test", "mode", "q8_0".to_owned()),
        ("test", "model_sha256", OTHER.to_owned()),
    ] {
        let set = |value: Option<&str>| {
            let pair = Pair::new();
            pair.edit(side, 3, "BUILD_INFO", |old| {
                old.lines()
                    .filter_map(|l| match l.split_once('=') {
                        Some((k, _)) if k == key => value.map(|v| format!("{key}={v}\n")),
                        _ => Some(format!("{l}\n")),
                    })
                    .collect()
            });
            pair
        };
        set(Some(&wrong)).refused(&format!("case 3: {side}: {key} is `{wrong}`, not `"));
        for missing in [None, Some("")] {
            set(missing).refused(&format!("case 3: {side}: BUILD_INFO has no {key}"));
        }
    }
}

#[test]
fn the_compiler_target_isa_and_threads_of_both_sides_are_required() {
    for (side, keys) in [
        ("reference", ["compiler", "host", "system_info", "threads"]),
        ("test", ["compiler", "target", "isa", "threads"]),
    ] {
        for key in keys {
            let pair = Pair::new();
            pair.edit(side, 2, "BUILD_INFO", |old| {
                old.lines()
                    .filter(|l| !l.starts_with(key))
                    .map(|l| format!("{l}\n"))
                    .collect()
            });
            pair.refused(&format!("case 2: {side}: BUILD_INFO has no {key}"));
        }
        let pair = Pair::new();
        pair.edit(side, 2, "BUILD_INFO", |old| {
            old.lines()
                .map(|l| {
                    if l.starts_with("threads=") {
                        "threads=0"
                    } else {
                        l
                    }
                })
                .map(|l| format!("{l}\n"))
                .collect()
        });
        pair.refused(&format!("case 2: {side}: threads is `0`"));
    }
}

#[test]
fn wrong_token_ids_are_refused() {
    let pair = Pair::new();
    pair.edit("test", 3, "tokens.txt", |_| "10 99 12\n".to_owned());
    pair.refused("case 3: test: token id 1 is 99, the reference ran 11");
    for side in ["reference", "test"] {
        for ids in ["10 11\n", "10 11 12 13\n"] {
            let pair = Pair::new();
            pair.edit(side, 3, "tokens.txt", |_| ids.to_owned());
            let n = ids.split(' ').count();
            pair.refused(&format!("case 3: {side}: tokens.txt has {n} ids, not 3"));
        }
    }
}

#[test]
fn a_missing_or_misshapen_tensor_is_refused() {
    let drop_line = |name: &'static str| {
        move |old: &str| -> String {
            old.lines()
                .filter(|l| !l.starts_with(name))
                .map(|l| format!("{l}\n"))
                .collect()
        }
    };
    for side in ["reference", "test"] {
        for name in ["l_out-1", "logits"] {
            let pair = Pair::new();
            pair.edit(side, 3, "index.tsv", drop_line(name));
            pair.refused(&format!("case 3: {side}: there is no tensor {name}"));
        }
        // The same twelve values, transposed.
        let pair = Pair::new();
        pair.edit(side, 3, "index.tsv", |old| {
            old.split_once("4,3,1,1")
                .map(|(a, b)| format!("{a}3,4,1,1{b}"))
                .unwrap()
        });
        pair.refused(&format!(
            "case 3: {side}: l_out-0 is f32 [3, 4, 1, 1], not f32 [4, 3, 1, 1]"
        ));
        let pair = Pair::new();
        pair.edit(side, 3, "index.tsv", |old| {
            old.split_once("f32\t")
                .map(|(a, b)| format!("{a}f16\t{b}"))
                .unwrap()
        });
        pair.refused(&format!("case 3: {side}: l_out-0 is f16 [4, 3, 1, 1]"));
    }
}

/// A tensor that the reference has and the profile leaves out is an omission.
/// One that only the test has is reported.
#[test]
fn a_tensor_outside_the_profile_is_refused_in_the_reference_and_counted_in_the_test() {
    let extra = |side: &str| {
        let pair = Pair::new();
        let dir = pair.side(side, 3);
        fs::copy(dir.join("l_out-0.f32"), dir.join("ffn_out-0.f32")).unwrap();
        pair.edit(side, 3, "index.tsv", |old| {
            format!("{old}ffn_out-0\tf32\t4,3,1,1\tffn_out-0.f32\n")
        });
        pair
    };
    extra("reference")
        .refused("case 3: reference: the profile has no bound for the tensor ffn_out-0");
    let report = extra("test").accept(STRICT);
    assert_eq!(report.failure, None);
    let want = "case 3: test: not in the profile and not scored: ffn_out-0\n";
    assert!(report.to_string().contains(want), "{report}");
}

#[test]
fn a_partial_reference_is_refused() {
    let pair = Pair::new();
    fs::remove_file(pair.side("reference", 3).join("l_out-1.f32")).unwrap();
    pair.refused("case 3: reference: ");

    let pair = Pair::new();
    fs::remove_dir_all(pair.side("reference", 2)).unwrap();
    pair.refused("case 2: reference: ");
}

#[test]
fn every_case_must_have_been_run() {
    let pair = Pair::new();
    fs::remove_dir_all(pair.side("test", 3)).unwrap();
    pair.refused("case 3: test: ");
}

#[test]
fn a_reference_that_is_complete_but_not_the_profiles_is_refused() {
    let pair = Pair::new();
    let profile = pair.profile(&[]);
    // Complete and consistent, with one other value.
    let row: Vec<u8> = [1.0f32, 2.0, 2.0, 4.5]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let dir = pair.side("reference", 3);
    fs::write(dir.join("l_out-0.f32"), row.repeat(3)).unwrap();
    evidence::write_sums(&dir).unwrap();
    let got = pair.try_accept(&profile).unwrap_err();
    assert!(
        got.starts_with("case 3: reference: SHA256SUMS has the SHA-256 "),
        "{got}"
    );
}

#[test]
fn a_changed_test_file_is_refused() {
    let pair = Pair::new();
    let path = pair.side("test", 3).join("logits.f32");
    let mut bytes = fs::read(&path).unwrap();
    bytes[0] ^= 1;
    fs::write(&path, bytes).unwrap();
    pair.refused("case 3: test: logits.f32 does not match SHA256SUMS");
}

/// A NaN fails where it is, whatever the bounds, and does not hide a failure
/// before it.
#[test]
fn a_test_value_that_is_not_finite_fails_at_its_position() {
    for (tensor, row) in [
        ("l_out-0", &[1.0, f32::NAN, 2.0, 4.0][..]),
        ("logits", &[f32::INFINITY, 0.0]),
        ("logits", &[0.0, f32::NEG_INFINITY]),
    ] {
        let pair = Pair::new();
        pair.set_row(3, tensor, 1, row);
        let failure = pair.accept(&[]).failure.unwrap();
        let at = (failure.case, failure.tensor.as_str(), failure.position);
        assert_eq!((at, failure.metric), ((3, tensor, Some(1)), "nmse"));
        assert!(!failure.measured.is_finite(), "{failure}");

        for (case, position) in [(2, 1), (3, 0)] {
            pair.set_row(case, "l_out-0", position, &[1.0, 2.0, 2.0, 4.5]);
            let failure = pair.accept(&[("nmse", "0")]).failure.unwrap();
            assert_eq!(failure.measured, 0.01, "{failure}");
            assert_eq!((failure.case, failure.position), (case, Some(position)));
            pair.set_row(case, "l_out-0", position, &[1.0, 2.0, 2.0, 4.0]);
        }
    }
}

/// The earlier case breaks a bound, and still there is no verdict.
#[test]
fn an_unusable_tensor_is_refused_whatever_was_scored_before_it() {
    let bytes = |row: [f32; 4]| -> Vec<u8> {
        let row: Vec<u8> = row.iter().flat_map(|v| v.to_le_bytes()).collect();
        row.repeat(3)
    };
    let nan = bytes([1.0, f32::NAN, 2.0, 4.0]);
    let short = &bytes([1.0; 4])[4..];
    for (side, file, want) in [
        ("reference", &nan[..], "`l_out-0` value 1 is NaN"),
        ("reference", short, "`l_out-0` has 44 bytes"),
        ("test", short, "`l_out-0` has 44 bytes"),
    ] {
        let pair = Pair::new();
        pair.set_row(2, "l_out-0", 0, &[9.0; 4]);
        let dir = pair.side(side, 3);
        fs::write(dir.join("l_out-0.f32"), file).unwrap();
        evidence::write_sums(&dir).unwrap();
        pair.refused(&format!("case 3: {side}: dump: {want}"));
    }
}

#[test]
fn the_report_gives_the_worst_value_of_each_tensor() {
    let pair = Pair::new();
    pair.set_row(3, "l_out-1", 0, &[1.0, 2.0, 2.0, 4.25]);
    pair.set_row(3, "l_out-1", 1, &[1.0, 2.0, 2.0, 4.5]);
    let text = pair.accept(&[]).to_string();
    let want = "case 3: l_out-1: nmse=1.000e-2 (position 1) max_abs=5.000e-1 (position 1)\n";
    assert!(text.contains(want), "{text}");
    pair.set_row(3, "l_out-1", 0, &[f32::NAN; 4]);
    pair.set_row(3, "l_out-1", 2, &[f32::NAN; 4]);
    let text = pair.accept(&[]).to_string();
    let want = "case 3: l_out-1: nmse=NaN (position 0) max_abs=NaN (position 0)\n";
    assert!(text.contains(want), "{text}");
    pair.set_row(3, "logits", 1, &[f32::NAN; 2]);
    let text = pair.accept(&[]).to_string();
    let want = " max_kld=NaN (position 1) mean_kld=NaN same_top=NaN%\n";
    assert!(text.contains(want), "{text}");
}

#[test]
fn a_changed_top_token_is_named_by_its_first_position() {
    let pair = Pair::new();
    pair.set_row(3, "logits", 1, &[1.0, 0.0]);
    pair.set_row(3, "logits", 2, &[1.0, 0.0]);
    let failure = pair.accept(&[("min_same_top", "100")]).failure.unwrap();
    assert_eq!(
        (failure.metric, failure.position),
        ("min_same_top", Some(1))
    );
}

/// A tensor with heads has its positions in `ne2`.
#[test]
fn a_tensor_with_heads_is_scored_by_position() {
    let pair = scratch();
    let q = |last: f32| Tensor {
        ne: [2, 2, 3, 1],
        data: [1.0, 2.0, 2.0, 4.0, 1.0, 2.0, 2.0, 4.0, 1.0, 2.0, 2.0, last].to_vec(),
    };
    let logits = Tensor {
        ne: [2, 3, 1, 1],
        data: [0.0, 1.0].repeat(3),
    };
    for (side, last) in [("reference", 4.0), ("test", 4.5)] {
        let tensors = [("Qcur-7", &q(last)), ("logits", &logits)];
        write(&pair.side(side, 3), &tensors, 3);
    }
    pair.edit("reference", 3, "BUILD_INFO", |_| REFERENCE_INFO.to_owned());
    let mut profile = pair.profile(&[("nmse", "0.0099")]);
    profile.cases.retain(|c| c.positions == 3);
    profile.tensors.remove(1);
    profile.tensors[0] = Expected {
        name: "Qcur-7".to_owned(),
        ggml_type: "f32".to_owned(),
        width: 2,
        heads: Some(2),
    };
    let failure = pair.try_accept(&profile).unwrap().failure.unwrap();
    assert_eq!(
        failure.to_string(),
        "case 3, tensor Qcur-7 (layer 7), position 2: nmse is 0.01, the bound is 0.0099"
    );
    // The same values with the heads and the positions exchanged.
    pair.edit("test", 3, "index.tsv", |old| {
        old.split_once("2,2,3,1")
            .map(|(a, b)| format!("{a}2,3,2,1{b}"))
            .unwrap()
    });
    assert_eq!(
        pair.try_accept(&profile).unwrap_err(),
        "case 3: test: Qcur-7 is f32 [2, 3, 2, 1], not f32 [2, 2, 3, 1]"
    );
}

/// Position 1 of the reference has its two top logits 0.005 apart, and the
/// third far below. Position 2 is decided by 1.
fn near_tie() -> Pair {
    let pair = scratch();
    let logits = Tensor {
        ne: [3, 3, 1, 1],
        data: vec![0.0, 0.0, 9.0, 5.0, 5.005, 1.0, 2.0, 1.0, 0.0],
    };
    for side in ["reference", "test"] {
        write(&pair.side(side, 3), &[("logits", &logits)], 3);
    }
    pair.edit("reference", 3, "BUILD_INFO", |_| REFERENCE_INFO.to_owned());
    pair
}

impl Pair {
    fn accept_near_tie(&self, near_tie: Option<f64>) -> Report {
        let mut profile = self.profile(&[("min_same_top", "100")]);
        profile.cases.retain(|c| c.positions == 3);
        profile.tensors.retain(|t| t.name == "logits");
        profile.tensors[0].width = 3;
        profile.bounds.near_tie = near_tie;
        self.try_accept(&profile).unwrap()
    }
}

#[test]
fn another_top_token_is_excused_only_when_the_reference_nearly_ties_it() {
    let pair = near_tie();
    pair.set_row(3, "logits", 1, &[5.005, 5.0, 1.0]);
    let report = pair.accept_near_tie(Some(1e-2));
    assert_eq!(report.failure, None);
    let text = report.to_string();
    let want = "case 3: reference top-1 margin: smallest 5.000e-3 (position 1), \
                1 of 3 positions below 0.01; other top token excused at positions: 1\n";
    assert!(text.contains(want), "{text}");
    assert!(text.contains(" same_top=66.67%\n"), "{text}");

    // Past the bound, and in a profile that has none.
    for near_tie in [Some(1e-3), None] {
        let failure = pair.accept_near_tie(near_tie).failure.unwrap();
        assert_eq!(
            (failure.metric, failure.position),
            ("min_same_top", Some(1))
        );
    }

    // The third token is no part of the tie.
    pair.set_row(3, "logits", 1, &[5.0, 5.005, 9.0]);
    let failure = pair.accept_near_tie(Some(1e-2)).failure.unwrap();
    assert_eq!(
        (failure.metric, failure.position),
        ("min_same_top", Some(1))
    );

    // Position 2 is no near-tie, and an excused position does not hide it.
    pair.set_row(3, "logits", 1, &[5.005, 5.0, 1.0]);
    pair.set_row(3, "logits", 2, &[1.0, 2.0, 0.0]);
    let failure = pair.accept_near_tie(Some(1e-2)).failure.unwrap();
    assert_eq!(failure.position, Some(2));
    assert!((66.6..66.7).contains(&failure.measured), "{failure}");
}

/// Position 2 of the reference has a margin of exactly 1.
#[test]
fn a_margin_on_the_bound_is_no_near_tie() {
    let pair = near_tie();
    pair.set_row(3, "logits", 2, &[1.0, 2.0, 0.0]);
    let report = pair.accept_near_tie(Some(1.0));
    assert_eq!(report.failure.as_ref().unwrap().position, Some(2));
    let text = report.to_string();
    assert!(text.contains("1 of 3 positions below 1\n"), "{text}");
}

/// Two equal logits are a tie that a bound of 0 does not excuse either.
#[test]
fn a_bound_of_0_excuses_nothing() {
    let pair = scratch();
    let row = |data: [f32; 2]| Tensor {
        ne: [2, 3, 1, 1],
        data: data.repeat(3),
    };
    for (side, data) in [("reference", [1.0, 1.0]), ("test", [0.0, 1.0])] {
        write(&pair.side(side, 3), &[("logits", &row(data))], 3);
    }
    pair.edit("reference", 3, "BUILD_INFO", |_| REFERENCE_INFO.to_owned());
    let mut profile = pair.profile(&[("min_same_top", "100")]);
    profile.cases.retain(|c| c.positions == 3);
    profile.tensors.retain(|t| t.name == "logits");
    for near_tie in [None, Some(0.0)] {
        profile.bounds.near_tie = near_tie;
        let failure = pair.try_accept(&profile).unwrap().failure.unwrap();
        assert_eq!((failure.metric, failure.measured), ("min_same_top", 0.0));
    }
}

#[test]
fn a_report_without_a_near_tie_bound_says_nothing_about_margins() {
    let text = Pair::new().accept(STRICT).to_string();
    assert!(!text.contains("margin"), "{text}");
}

#[test]
fn a_nan_is_not_excused_by_a_near_tie() {
    let pair = near_tie();
    // The top token is another one, so the bound would excuse it.
    pair.set_row(3, "logits", 1, &[f32::NAN, 5.005, 1.0]);
    let mut profile = pair.profile(&[]);
    profile.cases.retain(|c| c.positions == 3);
    profile.tensors.retain(|t| t.name == "logits");
    profile.tensors[0].width = 3;
    profile.bounds.near_tie = Some(1e9);
    let report = pair.try_accept(&profile).unwrap();
    assert!(report.failure.is_some());
    let text = report.to_string();
    assert!(text.contains(" same_top=NaN%\n"), "{text}");
    assert!(!text.contains("excused"), "{text}");
}

/// The compiled path can name another worktree that shares the target
/// directory, so use the one Cargo sets for this run.
fn repo_root() -> PathBuf {
    std::env::var_os("CARGO_MANIFEST_DIR")
        .map_or_else(|| env!("CARGO_MANIFEST_DIR").into(), PathBuf::from)
        .join("../..")
}

/// The committed llama.cpp results.
fn tiny_reference() -> String {
    let dir = repo_root().join("tools/tiny-model/reference");
    dir.to_str().unwrap().to_owned()
}

const TINY_SHA256: &str = "c70a6234f0f55b366105346fa5287993a20ef948cfcb7bcc4b8eb8a4170d9c1c";

/// The committed reference as if Scribe had computed it, with every value of
/// the last logits row changed by `rel`.
fn tiny(rel: f32) -> Pair {
    let pair = scratch();
    for n in [1, 17] {
        let from = evidence::read(Path::new(&tiny_reference()).join(n.to_string())).unwrap();
        let mut tensors: Vec<(&str, Tensor)> = Vec::new();
        for e in &from.dump.entries {
            tensors.push((&e.name, from.dump.read(&e.name).unwrap()));
        }
        let logits = &mut tensors.last_mut().unwrap().1;
        let row = logits.data.len() - logits.ne[0];
        let changed = perturb(&logits.data[row..], rel);
        logits.data[row..].copy_from_slice(&changed);
        let tensors: Vec<(&str, &Tensor)> = tensors.iter().map(|(n, t)| (*n, t)).collect();
        let dir = pair.0.join(n.to_string());
        dump::write(&dir, &tensors).unwrap();
        let mut run = run(&from.ids);
        run.model_sha256 = TINY_SHA256;
        evidence::write(&dir, &run).unwrap();
    }
    pair
}

fn accept_bin(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_accept"))
        .args(args)
        .output()
        .unwrap()
}

#[track_caller]
fn check(args: &[&str], code: i32) -> (String, String) {
    let out = accept_bin(args);
    assert_eq!(out.status.code(), Some(code), "{args:?}: {out:?}");
    let text = |bytes| String::from_utf8(bytes).unwrap();
    (text(out.stdout), text(out.stderr))
}

#[test]
fn the_binary_accepts_and_fails_the_published_profile() {
    let tiny_dir: &str = &tiny_reference();
    let good = tiny(0.0);
    let (stdout, _) = check(
        &["tiny-llama-f32", "1", tiny_dir, good.0.to_str().unwrap()],
        0,
    );
    assert!(stdout.starts_with("profile tiny-llama-f32 version 1, SHA-256 "));
    assert!(
        stdout.ends_with("\nACCEPTED by tiny-llama-f32 version 1\n"),
        "{stdout}"
    );

    let bad = tiny(1e-4);
    let (stdout, _) = check(
        &["tiny-llama-f32", "1", tiny_dir, bad.0.to_str().unwrap()],
        1,
    );
    assert!(
        stdout.contains("\nfirst failure: case 1, tensor logits, position 0: nmse is "),
        "{stdout}"
    );
    assert!(
        stdout.ends_with("\nREJECTED by tiny-llama-f32 version 1\n"),
        "{stdout}"
    );
}

/// The committed reference is complete evidence, but not of a Scribe run.
#[test]
fn the_reference_does_not_accept_itself() {
    let tiny_dir: &str = &tiny_reference();
    let (stdout, stderr) = check(&["tiny-llama-f32", "1", tiny_dir, tiny_dir], 1);
    assert_eq!(
        stderr,
        "error: case 1: test: BUILD_INFO has no engine, the profile needs `scribe`\n"
    );
    assert!(!stdout.contains("ACCEPTED"), "{stdout}");
}

#[test]
fn a_run_without_a_published_profile_is_not_accepted() {
    let tiny_dir: &str = &tiny_reference();
    let (_, stderr) = check(&["same-gguf-q8_0", "1", tiny_dir, tiny_dir], 1);
    assert!(
        stderr.starts_with("error: profile: there is no `same-gguf-q8_0` version 1; "),
        "{stderr}"
    );
    for args in [
        &[tiny_dir, tiny_dir][..],
        &["tiny-llama-f32", tiny_dir, tiny_dir],
        &[],
        &["a", "1", "b", "c", "d"],
    ] {
        let (stdout, stderr) = check(args, 2);
        assert!(stdout.is_empty());
        assert!(stderr.starts_with("usage: accept <PROFILE> <VERSION> <REF_DIR> <TEST_DIR>"));
    }
}

/// `compare` passes the same two directories, but says what it is.
#[test]
fn a_compare_run_says_that_it_is_only_a_report() {
    let dir = format!("{}/17", tiny_reference());
    let out = Command::new(env!("CARGO_BIN_EXE_compare"))
        .args([&dir, &dir, "--max-kld", "0"])
        .output()
        .unwrap();
    assert!(out.status.success(), "{out:?}");
    let stdout = String::from_utf8(out.stdout).unwrap();
    assert!(
        stdout.starts_with("report only: no acceptance profile was applied"),
        "{stdout}"
    );
    assert!(!stdout.contains("ACCEPTED"), "{stdout}");
}
