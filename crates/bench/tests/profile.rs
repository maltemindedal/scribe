//! The profile format: a valid profile parses, and each rule rejects a copy
//! that differs from it in one place.

#![allow(
    clippy::unwrap_used,
    reason = "test code: a failed unwrap is the test failing"
)]

use bench::profile::{self, Profile};

const VALID: &str = "\
# A comment.
format = 1
profile = tiny
version = 2

reference.llama_cpp_commit = abc
reference.llama_args = -t 3 -nr -ctk f32 -ctv f32 -fa off
reference.model_sha256 = aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
test.engine = scribe
test.architecture = llama
test.mode = scalar-f32
test.model_sha256 = aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
case.1 = bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb
case.17 = cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc
tensor.l_out-0 = f32 4
tensor.logits = f32 3
bound.nmse = 1e-9
bound.max_abs = 1e-4
bound.max_kld = 1e-8
bound.mean_kld = 1e-10
bound.min_same_top = 100
";

/// The keys of a Hugging Face reference in place of those of llama.cpp.
const VALID_2: &str = "\
format = 2
profile = tiny
version = 2
reference.engine = transformers
reference.transformers = 5.27.1
reference.torch = 2.16.0
reference.dtype = float32
reference.attn_implementation = eager
reference.config_sha256 = dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd
reference.model_sha256 = eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee
test.engine = scribe
test.architecture = qwen3
test.mode = scalar-f32
test.model_sha256 = aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
case.1 = bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb
tensor.Qcur-0 = f32 128,16
tensor.logits = f32 3
bound.nmse = 1e-4
bound.max_abs = 1
bound.max_kld = 1e-3
bound.mean_kld = 1e-4
bound.min_same_top = 100
bound.near_tie = 1e-2
";

/// `VALID` with the one line that starts with `key =` changed to `line`.
fn with(key: &str, line: &str) -> String {
    change(VALID, key, line)
}

fn change(text: &str, key: &str, line: &str) -> String {
    let mut hits = 0;
    let out = text
        .lines()
        .map(|l| {
            let hit = l.split_once(" =").is_some_and(|(k, _)| k == key);
            hits += usize::from(hit);
            if hit { line } else { l }
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert_eq!(hits, 1, "{key}");
    out
}

#[track_caller]
fn refused(text: &str, want: &str) {
    let got = Profile::parse(text).unwrap_err().to_string();
    assert_eq!(got, format!("profile: {want}"));
}

#[test]
fn a_valid_profile_parses() {
    let p = Profile::parse(VALID).unwrap();
    assert_eq!((p.name.as_str(), p.version), ("tiny", 2));
    let positions: Vec<usize> = p.cases.iter().map(|c| c.positions).collect();
    assert_eq!(positions, [1, 17]);
    assert_eq!(p.cases[1].reference_sha256, "c".repeat(64));
    let tensors: Vec<_> = p
        .tensors
        .iter()
        .map(|t| (t.name.as_str(), t.ggml_type.as_str(), t.width))
        .collect();
    assert_eq!(tensors, [("l_out-0", "f32", 4), ("logits", "f32", 3)]);
    let flags = "-t 3 -nr -ctk f32 -ctv f32 -fa off";
    assert!(
        p.reference
            .contains(&("llama_args".to_owned(), flags.to_owned()))
    );
    assert!(p.test.contains(&("engine".to_owned(), "scribe".to_owned())));
    let b = p.bounds;
    assert_eq!((b.nmse, b.max_abs, b.max_kld), (1e-9, 1e-4, 1e-8));
    assert_eq!((b.mean_kld, b.min_same_top), (1e-10, 100.0));
    // Without the bound, no other top token is excused.
    assert_eq!(b.near_tie, None);
}

#[test]
fn a_valid_transformers_profile_parses() {
    let p = Profile::parse(VALID_2).unwrap();
    assert_eq!(p.bounds.near_tie, Some(1e-2));
    assert_eq!(p.tensors[0].ne(17), [128, 16, 17, 1]);
    assert_eq!(p.tensors[0].values(), 2048);
    assert_eq!(p.tensors[1].ne(17), [3, 17, 1, 1]);
    assert_eq!(p.tensors[1].values(), 3);
    for (key, value) in [
        ("engine", "transformers"),
        ("dtype", "float32"),
        ("attn_implementation", "eager"),
    ] {
        assert!(p.reference.contains(&(key.to_owned(), value.to_owned())));
    }
}

#[test]
fn a_transformers_profile_must_fix_every_key_that_decides_the_reference() {
    for key in [
        "reference.engine",
        "reference.transformers",
        "reference.torch",
        "reference.dtype",
        "reference.attn_implementation",
        "reference.config_sha256",
        "reference.model_sha256",
        "test.model_sha256",
        "bound.near_tie",
    ] {
        refused(&change(VALID_2, key, ""), &format!("`{key}` is missing"));
    }
    for key in ["reference.config_sha256", "reference.model_sha256"] {
        refused(
            &change(VALID_2, key, &format!("{key} = abc")),
            &format!("`{key}` needs 64 lowercase hex digits, not `abc`"),
        );
    }
    refused(
        &change(VALID_2, "bound.near_tie", "bound.near_tie = nan"),
        "`bound.near_tie` needs a finite number that is at least 0, not `nan`",
    );
}

/// A bf16 or SDPA run differs from the f32 eager one even for a perfect engine.
#[test]
fn a_transformers_reference_must_be_float32_and_eager() {
    for (key, want, bad) in [
        ("engine", "transformers", "vllm"),
        ("dtype", "float32", "bfloat16"),
        ("attn_implementation", "eager", "sdpa"),
    ] {
        let key = format!("reference.{key}");
        refused(
            &change(VALID_2, &key, &format!("{key} = {bad}")),
            &format!("`{key}` must be `{want}` in format 2, not `{bad}`"),
        );
    }
}

#[test]
fn a_tensor_has_a_width_and_in_format_2_perhaps_heads() {
    const NAME: &str = "tensor.Qcur-0";
    let huge = format!("f32 {},2", usize::MAX);
    for bad in ["f32 128,0", "f32 128,", "f32 128,16,1", "f32 0,16", &huge] {
        refused(
            &change(VALID_2, NAME, &format!("{NAME} = {bad}")),
            &format!("`{NAME}` needs a type and a width, not `{bad}`"),
        );
    }
    refused(
        &with("tensor.l_out-0", "tensor.l_out-0 = f32 128,16"),
        "`tensor.l_out-0` needs a type and a width, not `f32 128,16`",
    );
}

/// The bound is optional for llama.cpp, and checked like the others.
#[test]
fn a_format_1_profile_may_have_a_near_tie_bound() {
    let p = Profile::parse(&format!("{VALID}bound.near_tie = 0.4\n")).unwrap();
    assert_eq!(p.bounds.near_tie, Some(0.4));
    for value in ["nan", "inf", "-1", "x"] {
        refused(
            &format!("{VALID}bound.near_tie = {value}\n"),
            &format!("`bound.near_tie` needs a finite number that is at least 0, not `{value}`"),
        );
    }
}

#[test]
fn every_key_that_decides_a_verdict_is_required() {
    for key in [
        "format",
        "profile",
        "version",
        "reference.llama_cpp_commit",
        "reference.llama_args",
        "reference.model_sha256",
        "test.engine",
        "test.architecture",
        "test.mode",
        "test.model_sha256",
        "bound.nmse",
        "bound.max_abs",
        "bound.max_kld",
        "bound.mean_kld",
        "bound.min_same_top",
    ] {
        refused(&with(key, ""), &format!("`{key}` is missing"));
    }
    refused(&with("tensor.logits", ""), "`tensor.logits` is missing");
    let no_case: Vec<&str> = VALID.lines().filter(|l| !l.starts_with("case.")).collect();
    refused(&no_case.join("\n"), "there is no `case.<positions>`");
}

#[test]
fn a_bound_must_be_finite_and_in_its_range() {
    for metric in ["nmse", "max_abs", "max_kld", "mean_kld", "min_same_top"] {
        let key = format!("bound.{metric}");
        for bad in ["nan", "inf", "-inf", "-1e-9", "1e999", "x"] {
            let what = if metric == "min_same_top" {
                "a percentage from 0 to 100"
            } else {
                "a finite number that is at least 0"
            };
            let line = format!("{key} = {bad}");
            refused(
                &with(&key, &line),
                &format!("`{key}` needs {what}, not `{bad}`"),
            );
        }
    }
    refused(
        &with("bound.min_same_top", "bound.min_same_top = 100.1"),
        "`bound.min_same_top` needs a percentage from 0 to 100, not `100.1`",
    );
}

#[test]
fn a_llama_cpp_reference_must_state_the_kv_types_and_flash_attention() {
    for (flag, args) in [
        ("-ctk", "-t 3 -nr -ctv f32 -fa off"),
        ("-ctv", "-t 3 -nr -ctk f32 -fa off"),
        ("-fa", "-t 3 -nr -ctk f32 -ctv f32"),
        ("-fa", "-t 3 -nr -ctk f32 -ctv f32 -fa"),
        ("-ctk", "-t 3 -nr -ctk -ctv f32 -fa off"),
        // llama.cpp decides, or takes the last one.
        ("-fa", "-t 3 -nr -ctk f32 -ctv f32 -fa auto"),
        ("-ctk", "-t 3 -nr -ctk f32 -ctv f32 -fa off -ctk f16"),
    ] {
        let line = format!("reference.llama_args = {args}");
        refused(
            &with("reference.llama_args", &line),
            &format!("`reference.llama_args` does not fix {flag} to one value"),
        );
    }
}

#[test]
fn malformed_lines_are_refused() {
    let short = "a".repeat(63);
    let upper = "A".repeat(64);
    for (key, line, want) in [
        (
            "format",
            "format = 3",
            "format `3` is not supported, only `1` and `2`",
        ),
        (
            "version",
            "version = 0",
            "`version` needs a whole number that is at least 1, not `0`",
        ),
        (
            "version",
            "version = x",
            "`version` needs a whole number that is at least 1, not `x`",
        ),
        (
            "version",
            "version",
            "line 4: expected `key = value`, got `version`",
        ),
        ("version", "version =", "line 4: `version` has no value"),
        (
            "version",
            "format = 1",
            "line 4: `format` is already set on line 2",
        ),
        (
            "tensor.l_out-0",
            "tensor.l_out-0 = f32",
            "`tensor.l_out-0` needs a type and a width, not `f32`",
        ),
        (
            "tensor.l_out-0",
            "tensor.l_out-0 = f32 0",
            "`tensor.l_out-0` needs a type and a width, not `f32 0`",
        ),
        (
            "case.17",
            "case.0 = cccc",
            "`case.0` needs a number of positions that is at least 1",
        ),
        // `017` and `17` would be the same case in different directories.
        (
            "case.17",
            "case.017 = cccc",
            "`case.017` needs a number of positions that is at least 1",
        ),
        ("bound.nmse", "bound.nmsee = 1", "unknown key `bound.nmsee`"),
    ] {
        refused(&with(key, line), want);
    }
    for bad in [&short, &upper] {
        for key in ["case.17", "reference.model_sha256", "test.model_sha256"] {
            refused(
                &with(key, &format!("{key} = {bad}")),
                &format!("`{key}` needs 64 lowercase hex digits, not `{bad}`"),
            );
        }
    }
}

#[test]
fn an_unknown_profile_or_version_is_refused_and_lists_the_published_ones() {
    let known = profile::PUBLISHED
        .iter()
        .map(|p| format!("{} {}", p.name, p.version))
        .collect::<Vec<_>>()
        .join(", ");
    for (name, version) in [("same-gguf-q8_0", "1"), ("tiny-llama-f32", "999")] {
        let got = profile::find(name, version).unwrap_err().to_string();
        assert_eq!(
            got,
            format!(
                "profile: there is no `{name}` version {version}; the published profiles are: {known}"
            )
        );
    }
}

/// A verdict is only repeatable while its profile stays the same. To change
/// one, publish a new version. Never update a digest here.
#[test]
fn published_profiles_do_not_change() {
    let pinned = [
        (
            "tiny-llama-f32",
            1,
            "b3bc2fd242ba88af5ee21cca77187be75940c348700745033726c68f86fd02db",
        ),
        (
            "qwen3-0.6b-f32",
            1,
            "f3384f438ce2f54d15d84716696f54a6e5f732570dc58f1d667606d35519a31a",
        ),
        (
            "qwen3-0.6b-q8_0",
            1,
            "cd9b6a7df35e84cf8a02feed4d5fd98fb514922e8a38b8d4967e88c3c12cba11",
        ),
    ];
    assert_eq!(profile::PUBLISHED.len(), pinned.len());
    for (published, (name, version, sha256)) in profile::PUBLISHED.iter().zip(pinned) {
        assert_eq!((published.name, published.version), (name, version));
        let parsed = Profile::parse(published.text).unwrap();
        assert_eq!((parsed.name.as_str(), parsed.version), (name, version));
        assert_eq!(published.sha256(), sha256, "{name} version {version}");
    }
}
