//! Runs `scribe dump-logits` on the real Qwen3-0.6B.
//!
//! The first test needs only the pinned Q8_0 file, and CI runs it. The other two
//! need files that `cargo xtask reference` writes. All need an optimised build,
//! because hashing the model takes minutes without one. For the other two:
//!
//! ```sh
//! cargo test --release -p cli --test qwen3 -- --ignored transformers
//! ```

#![allow(
    clippy::unwrap_used,
    clippy::panic,
    reason = "test code: a failed unwrap is the test failing"
)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::{Mutex, MutexGuard};

use bench::profile::{self, Profile};
use bench::{accept, evidence};

/// A reference margin below this is a near-tie (#23).
const NEAR_TIE: f64 = 1e-2;

/// Each run takes up to 5 GB, so there is one at a time.
fn one_at_a_time() -> MutexGuard<'static, ()> {
    static RUN: Mutex<()> = Mutex::new(());
    // After a failed test the lock is poisoned, and that does not matter here.
    RUN.lock().unwrap_or_else(|e| e.into_inner())
}

/// The compiled path can name another worktree that shares the target
/// directory, so use the one Cargo sets for this run.
fn repo_root() -> PathBuf {
    std::env::var_os("CARGO_MANIFEST_DIR")
        .map_or_else(|| env!("CARGO_MANIFEST_DIR").into(), PathBuf::from)
        .join("../..")
}

fn models() -> PathBuf {
    std::env::var_os("SCRIBE_MODELS").map_or_else(|| repo_root().join("models"), PathBuf::from)
}

fn dump_logits(model: &str, ids: &[u32], args: &[&Path]) -> Output {
    let ids: Vec<String> = ids.iter().map(u32::to_string).collect();
    Command::new(env!("CARGO_BIN_EXE_scribe"))
        .arg("dump-logits")
        .arg(models().join(model))
        .args(["--ids", &ids.join(",")])
        .args(args)
        .output()
        .unwrap()
}

/// The token with the largest logit at each printed position.
#[track_caller]
fn top_tokens(out: &Output) -> Vec<u32> {
    assert!(out.status.success(), "{out:?}");
    let lines = str::from_utf8(&out.stdout).unwrap().lines();
    lines
        .filter(|line| !line.starts_with("wrote "))
        .enumerate()
        .map(|(position, line)| {
            let mut fields = line.split('\t');
            assert_eq!(fields.next().unwrap(), position.to_string());
            let (id, _) = fields.next().unwrap().split_once(':').unwrap();
            id.parse().unwrap()
        })
        .collect()
}

/// A private directory, removed on drop.
struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Self {
        let name = format!("scribe-qwen3-{}-{tag}", std::process::id());
        let dir = std::env::temp_dir().join(name);
        fs::create_dir(&dir).unwrap();
        Scratch(dir)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn read_ids(path: &Path) -> Vec<u32> {
    let text = fs::read_to_string(path).unwrap();
    text.split_whitespace()
        .map(|id| id.parse().unwrap())
        .collect()
}

/// What Hugging Face gives in `f32` after each prefix of the ids below, on the
/// weights before quantisation. The Q8_0 weights change the choice at the first
/// position and at no other.
const TOP_TOKENS: [u32; 17] = [
    15846, 558, 374, 594, 705, 38393, 323, 323, 566, 1030, 2677, 1899, 11, 1635, 1635, 13, 1260,
];

#[test]
#[ignore = "needs models/Qwen3-0.6B-Q8_0.gguf, and an optimised build"]
fn dump_logits_runs_the_pinned_qwen3_q8_0_file() {
    const MODEL: &str = "Qwen3-0.6B-Q8_0.gguf";
    let _one = one_at_a_time();
    let ids = read_ids(&repo_root().join("tools/llama.cpp/tokens/Qwen3-0.6B-Q8_0-17.txt"));
    let scratch = Scratch::new("q8_0");
    let dir = scratch.0.join("dump");

    // The vocabulary has 151936 tokens.
    let out = dump_logits(MODEL, &[785, 151_936], &["--dump-dir".as_ref(), &dir]);
    assert_eq!(out.status.code(), Some(1));
    let want = "error: token id 151936 at position 1 is outside the vocabulary of 151936\n";
    assert_eq!(str::from_utf8(&out.stderr).unwrap(), want);
    assert!(!dir.exists());

    let args: [&Path; 3] = ["--all-positions".as_ref(), "--dump-dir".as_ref(), &dir];
    let top = top_tokens(&dump_logits(MODEL, &ids, &args));
    assert_eq!(top.len(), 17);
    assert_eq!(top[1..], TOP_TOKENS[1..]);

    // The names and shapes that the profile of the F32 file has.
    let run = evidence::read(&dir).unwrap();
    assert_eq!(run.ids, ids);
    assert_eq!(run.info["architecture"], "qwen3");
    let published = profile::find("qwen3-0.6b-f32", "1").unwrap();
    let expected = Profile::parse(published.text).unwrap().tensors;
    assert_eq!((expected.len(), run.dump.entries.len()), (479, 479));
    for want in &expected {
        let ne = run.dump.entry(&want.name).map(|entry| entry.ne);
        assert_eq!(ne, Some(want.ne(17)), "{}", want.name);
    }
    let logits = run.dump.read("logits").unwrap();
    for (row, top) in logits.data.as_chunks::<151_936>().0.iter().zip(top) {
        assert!(row.iter().all(|v| *v <= row[top as usize]));
    }
}

#[test]
#[ignore = "needs models/Qwen3-0.6B-F32.gguf and its dumps (cargo xtask reference), and --release"]
fn qwen3_agrees_with_transformers_at_every_layer() {
    let _one = one_at_a_time();
    let published = profile::find("qwen3-0.6b-f32", "1").unwrap();
    let profile = Profile::parse(published.text).unwrap();
    let reference = models().join("reference/hf/Qwen3-0.6B");
    let scratch = Scratch::new("accept");
    for case in &profile.cases {
        let n = case.positions.to_string();
        let ids = read_ids(&reference.join(&n).join("tokens.txt"));
        let dir = scratch.0.join(&n);
        let out = dump_logits("Qwen3-0.6B-F32.gguf", &ids, &["--dump-dir".as_ref(), &dir]);
        assert!(out.status.success(), "{out:?}");
    }
    let report = accept::run(&profile, &reference, &scratch.0).unwrap();
    println!("{report}");
    assert_eq!(report.failure, None);
}

/// One step of the committed continuation: the token, how far its logit was
/// above the next one, and that next token.
struct Step {
    token: u32,
    margin: f64,
    runner_up: u32,
}

fn greedy_reference() -> (Vec<u32>, Vec<Step>) {
    let path = repo_root().join("tools/reference/greedy/Qwen3-0.6B.txt");
    let text = fs::read_to_string(path).unwrap();
    let (mut prompt, mut steps) = (Vec::new(), Vec::new());
    for line in text.lines() {
        if let Some(ids) = line.strip_prefix("prompt=") {
            prompt = ids.split(' ').map(|id| id.parse().unwrap()).collect();
        } else if !line.contains('=') {
            let fields: Vec<&str> = line.split(' ').collect();
            let [token, margin, runner_up] = fields[..] else {
                panic!("{line}")
            };
            steps.push(Step {
                token: token.parse().unwrap(),
                margin: margin.parse().unwrap(),
                runner_up: runner_up.parse().unwrap(),
            });
        }
    }
    assert_eq!((prompt.len(), steps.len()), (17, 64));
    (prompt, steps)
}

/// One pass over the prompt and the reference's tokens gives Scribe's choice
/// after each prefix, because no logit depends on a later token
/// (`a_prefix_has_the_same_bits_alone` in `model`). While every choice agrees,
/// these are the tokens that greedy decoding gives. After a near-tie the rest is
/// still on the reference's prefix.
#[test]
#[ignore = "needs models/Qwen3-0.6B-F32.gguf (cargo xtask reference), and --release"]
fn qwen3_continues_a_prompt_as_transformers_does() {
    let _one = one_at_a_time();
    let (prompt, steps) = greedy_reference();
    let tokens = steps.iter().map(|s| s.token);
    let ids: Vec<u32> = prompt.iter().copied().chain(tokens).collect();
    let out = dump_logits("Qwen3-0.6B-F32.gguf", &ids, &["--all-positions".as_ref()]);
    let top = top_tokens(&out);
    assert_eq!(top.len(), ids.len());
    let mut equal = 0;
    for (i, (step, &got)) in steps.iter().zip(&top[prompt.len() - 1..]).enumerate() {
        let near_tie = step.margin < NEAR_TIE && got == step.runner_up;
        assert!(
            got == step.token || near_tie,
            "step {i}: {got}, not {} with a margin of {}",
            step.token,
            step.margin
        );
        equal += usize::from(got == step.token);
    }
    println!("{equal} of {} tokens are equal", steps.len());
}
