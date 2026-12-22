//! The `compare` binary fails when the test dump is incomplete or holds
//! non-finite values, instead of reporting success.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "test code: a failed unwrap is the test failing"
)]

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

use bench::dump::{self, Tensor};

/// A private path in the temp directory, removed on drop.
struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

impl std::ops::Deref for Scratch {
    type Target = Path;
    fn deref(&self) -> &Path {
        &self.0
    }
}

impl AsRef<Path> for Scratch {
    fn as_ref(&self) -> &Path {
        self
    }
}

fn dir(tag: &str) -> Scratch {
    static N: AtomicUsize = AtomicUsize::new(0);
    let n = N.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!(
        "scribe-compare-cli-{}-{tag}-{n}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&d);
    Scratch(d)
}

fn logits(values: Vec<f32>) -> Tensor {
    Tensor {
        ne: [3, values.len() / 3, 1, 1],
        data: values,
    }
}

fn act() -> Tensor {
    Tensor {
        ne: [2, 1, 1, 1],
        data: vec![1.0, -1.0],
    }
}

fn compare(reference: &Path, test: &Path, options: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_compare"))
        .args([reference, test])
        .args(options)
        .output()
        .unwrap()
}

fn run(reference: &Path, test: &Path) -> i32 {
    let options = ["--max-kld", "0", "--min-same-top", "100"];
    compare(reference, test, &options).status.code().unwrap()
}

fn reference() -> Scratch {
    let r = dir("ref");
    dump::write(
        &r,
        &[
            ("l_out-0", &act()),
            ("logits", &logits(vec![0.0, 1.0, 2.0])),
        ],
    )
    .unwrap();
    r
}

#[test]
fn identical_dumps_pass() {
    let r = reference();
    assert_eq!(run(&r, &r), 0);
}

#[test]
fn a_test_dump_missing_an_activation_fails() {
    let (r, t) = (reference(), dir("no-act"));
    dump::write(&t, &[("logits", &logits(vec![0.0, 1.0, 2.0]))]).unwrap();
    assert_eq!(run(&r, &t), 1);
}

#[test]
fn a_test_dump_missing_logits_fails() {
    let (r, t) = (reference(), dir("no-logits"));
    dump::write(&t, &[("l_out-0", &act())]).unwrap();
    assert_eq!(run(&r, &t), 1);
}

#[test]
fn an_empty_test_dump_fails() {
    let (r, t) = (reference(), dir("empty-test"));
    dump::write(&t, &[]).unwrap();
    assert_eq!(run(&r, &t), 1);
}

#[test]
fn an_empty_reference_fails() {
    let r = dir("empty-ref");
    dump::write(&r, &[]).unwrap();
    assert_eq!(run(&r, &r), 1);
}

#[test]
fn nan_or_infinite_test_logits_fail() {
    let r = reference();
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let t = dir("nonfinite");
        dump::write(
            &t,
            &[
                ("l_out-0", &act()),
                ("logits", &logits(vec![0.0, bad, 2.0])),
            ],
        )
        .unwrap();
        assert_eq!(run(&r, &t), 1, "logit {bad}");
    }
}

#[test]
fn negative_infinity_only_in_the_reference_fails() {
    let (r, t) = (dir("neg-inf-ref"), dir("neg-inf-test"));
    dump::write(
        &r,
        &[
            ("l_out-0", &act()),
            ("logits", &logits(vec![f32::NEG_INFINITY, 1.0, 2.0])),
        ],
    )
    .unwrap();
    dump::write(
        &t,
        &[
            ("l_out-0", &act()),
            ("logits", &logits(vec![0.0, 1.0, 2.0])),
        ],
    )
    .unwrap();
    assert_eq!(run(&r, &t), 1);
}

#[test]
fn a_nan_activation_fails() {
    let (r, t) = (reference(), dir("nan-act"));
    let bad = Tensor {
        ne: [2, 1, 1, 1],
        data: vec![1.0, f32::NAN],
    };
    dump::write(
        &t,
        &[("l_out-0", &bad), ("logits", &logits(vec![0.0, 1.0, 2.0]))],
    )
    .unwrap();
    assert_eq!(run(&r, &t), 1);
}

/// #88 and #101: each of these shapes panicked in some build profile, or
/// passed as a perfect match in release. CI runs this in debug; run it with
/// `--release` too, where the arithmetic wraps instead of panicking.
#[test]
#[expect(clippy::disallowed_methods, reason = "the test sets the size")]
fn a_malformed_logits_shape_exits_1_and_names_logits() {
    for (shape, bytes) in [
        ("0,1,1,1", 0),
        ("3,6148914691236517206,1,1", 8),
        ("4611686018427387904,4,1,1", 0),
        ("4611686018427387904,1,1,1", 0),
        ("2,0,1,1", 0),
    ] {
        let d = dir("shape");
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("values.f32"), vec![0; bytes]).unwrap();
        let index = format!("logits\tf32\t{shape}\tvalues.f32\n");
        std::fs::write(d.join("index.tsv"), index).unwrap();
        let out = compare(&d, &d, &["--max-kld", "0", "--min-same-top", "100"]);
        let stderr = String::from_utf8(out.stderr).unwrap();
        assert_eq!(out.status.code(), Some(1), "{shape}: {stderr}");
        let at = "dump: index.tsv line 1: `logits`: ";
        let want = format!("error: reference {at}");
        assert!(stderr.starts_with(&want), "{shape}: {stderr}");
        assert!(out.stdout.is_empty(), "{shape} was compared");

        let out = compare(&reference(), &d, &[]);
        let stderr = String::from_utf8(out.stderr).unwrap();
        assert_eq!(out.status.code(), Some(1), "{shape}: {stderr}");
        assert!(stderr.starts_with(&format!("error: test {at}")), "{stderr}");
    }
}

/// Writes a dump holding only `logits`, two tokens per position.
fn two_token_logits(tag: &str, values: &[f32]) -> Scratch {
    let d = dir(tag);
    let t = Tensor {
        ne: [2, values.len() / 2, 1, 1],
        data: values.to_vec(),
    };
    dump::write(&d, &[("logits", &t)]).unwrap();
    d
}

/// #88: these gave KLD 1.386294, because `1e30 + ln 2` rounds to `1e30`.
#[test]
fn uniform_rows_at_different_offsets_are_identical() {
    let r = two_token_logits("uniform-1e30", &[1e30, 1e30]);
    let t = two_token_logits("uniform-0", &[0.0, 0.0]);
    let options = ["--max-kld", "1e-12", "--min-same-top", "100"];
    for (r, t) in [(&r, &t), (&t, &r)] {
        let out = compare(r, t, &options);
        assert_eq!(out.status.code(), Some(0), "{out:?}");
    }
}

#[test]
fn a_kld_bound_is_checked_against_a_hand_computed_value() {
    // P = [0.25, 0.75] and Q = [0.5, 0.5], so KL(P || Q) is
    // 0.25 ln 0.5 + 0.75 ln 1.5 = 0.130812. KL(Q || P) is 0.143841.
    let p = two_token_logits("kld-p", &[0.0, 3f32.ln()]);
    let q = two_token_logits("kld-q", &[0.0, 0.0]);
    let out = compare(&p, &q, &["--max-kld", "0.1309", "--max-max-kld", "0.1309"]);
    assert_eq!(out.status.code(), Some(0), "{out:?}");
    for bound in ["--max-kld", "--max-max-kld"] {
        let out = compare(&p, &q, &[bound, "0.1308"]);
        assert_eq!(out.status.code(), Some(1), "{bound}: {out:?}");
    }
}

#[test]
fn a_changed_top_token_breaks_the_same_top_bound() {
    let r = two_token_logits("top-ref", &[1.0, 0.0, 0.0, 1.0]);
    let t = two_token_logits("top-test", &[1.0, 0.0, 1.0, 0.0]);
    let out = compare(&r, &t, &["--min-same-top", "50"]);
    assert_eq!(out.status.code(), Some(0), "{out:?}");
    let out = compare(&r, &t, &["--min-same-top", "50.1"]);
    assert_eq!(out.status.code(), Some(1), "{out:?}");
}

#[test]
fn a_limit_that_is_not_finite_or_not_in_its_range_is_a_usage_error() {
    let r = reference();
    let refused = [
        ("--max-kld", &["nan", "inf", "1e999", "-1e-9", "x"][..]),
        ("--max-max-kld", &["nan", "inf", "-1e-9"]),
        ("--min-same-top", &["nan", "inf", "-1e-9", "100.1"]),
        // 1e39 is finite as `f64` and infinite as the `f32` it is used as.
        ("--perturb", &["nan", "inf", "1e39"]),
    ];
    for (flag, values) in refused {
        for value in values {
            let out = compare(&r, &r, &[flag, value]);
            let stderr = String::from_utf8(out.stderr).unwrap();
            assert_eq!(out.status.code(), Some(2), "{flag} {value}: {stderr}");
            assert!(stderr.starts_with(&format!("{flag} needs ")), "{stderr}");
        }
    }
    for options in [
        ["--max-kld", "0", "--min-same-top", "0"],
        ["--max-max-kld", "1e300", "--min-same-top", "100"],
    ] {
        assert_eq!(compare(&r, &r, &options).status.code(), Some(0));
    }
}

#[test]
fn a_dump_of_activations_only_is_compared_when_no_kld_bound_is_set() {
    let r = dir("act-only");
    dump::write(&r, &[("l_out-0", &act())]).unwrap();
    let out = compare(&r, &r, &[]);
    assert_eq!(out.status.code(), Some(0), "{out:?}");
    assert!(String::from_utf8(out.stdout).unwrap().contains("l_out-0"));
    for bound in ["--max-kld", "--max-max-kld", "--min-same-top"] {
        let out = compare(&r, &r, &[bound, "0"]);
        assert_eq!(out.status.code(), Some(1), "{bound}: {out:?}");
    }
}

#[test]
fn an_unreadable_tensor_is_named_and_the_others_are_still_compared() {
    let bad = Tensor {
        ne: [2, 1, 1, 1],
        data: vec![1.0, f32::NAN],
    };
    let l = logits(vec![0.0, 1.0, 2.0]);
    let (good, nan) = (dir("diag-good"), dir("diag-nan"));
    for (d, first) in [(&good, &act()), (&nan, &bad)] {
        dump::write(
            d,
            &[("l_out-0", first), ("l_out-1", &act()), ("logits", &l)],
        )
        .unwrap();
    }
    for (r, t, side) in [(&good, &nan, "test"), (&nan, &good, "reference")] {
        let out = compare(r, t, &[]);
        assert_eq!(out.status.code(), Some(1), "{out:?}");
        let stdout = String::from_utf8(out.stdout).unwrap();
        assert!(
            stdout.contains(&format!("{side} dump: `l_out-0` value 1 is NaN")),
            "{stdout}"
        );
        assert!(stdout.contains("\nl_out-1 "), "{stdout}");
        assert!(stdout.contains("\nlogits: positions=1 "), "{stdout}");
    }
}

#[test]
fn a_tensor_of_another_shape_than_the_reference_fails() {
    for name in ["l_out-0", "logits"] {
        let r = dir("shape-ref");
        let ne = [2, 3, 1, 1];
        let data = [1.0; 6].to_vec();
        dump::write(&r, &[(name, &Tensor { ne, data })]).unwrap();
        // The transposed tensor has the same six values.
        for ne in [[3, 2, 1, 1], [2, 2, 1, 1]] {
            let t = dir("shape-test");
            #[expect(clippy::disallowed_methods, reason = "the test sets the size")]
            let data = vec![1.0; ne[0] * ne[1]];
            dump::write(&t, &[(name, &Tensor { ne, data })]).unwrap();
            let out = compare(&r, &t, &[]);
            let stdout = String::from_utf8(out.stdout).unwrap();
            assert_eq!(out.status.code(), Some(1), "{name} {ne:?}: {stdout}");
            let want = format!("shape {ne:?} != reference [2, 3, 1, 1]");
            assert!(stdout.contains(&want), "{name}: {stdout}");
        }
    }
}

#[test]
fn an_activation_in_the_bad_band_fails() {
    let (r, t) = (dir("band-ref"), dir("band-test"));
    dump::write(&r, &[("l_out-0", &act())]).unwrap();
    let other = Tensor {
        ne: act().ne,
        data: vec![1.0, 1.0],
    };
    dump::write(&t, &[("l_out-0", &other)]).unwrap();
    let out = compare(&r, &t, &[]);
    assert_eq!(out.status.code(), Some(1), "{out:?}");
}
