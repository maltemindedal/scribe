//! Runs `scribe dump-logits` on the real Qwen3-0.6B.
//!
//! The first test needs only the pinned Q8_0 file, and CI runs it. All need an
//! optimised build, because hashing the model takes minutes without one. The
//! other four run by hand. Two need files that `cargo xtask reference` writes,
//! and two hold for one platform (`tools/llama.cpp/README.md`):
//!
//! ```sh
//! cargo test --release -p cli --test qwen3 -- --ignored transformers
//! cargo test --release -p cli --test qwen3 -- --ignored llama_cpp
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

/// With the scalar kernels, which the profiles are for.
fn dump_logits(model: &str, ids: &[u32], args: &[&Path]) -> Output {
    dump_logits_with("1", model, ids, args)
}

/// With this value of `SCRIBE_FORCE_SCALAR`.
fn dump_logits_with(force_scalar: &str, model: &str, ids: &[u32], args: &[&Path]) -> Output {
    let ids: Vec<String> = ids.iter().map(u32::to_string).collect();
    Command::new(env!("CARGO_BIN_EXE_scribe"))
        .env("SCRIBE_FORCE_SCALAR", force_scalar)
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

/// What the pinned llama.cpp gives after each prefix of the ids below, on the
/// same file with K and V in `f32`. Its NEON and its scalar kernels agree.
///
/// Hugging Face gives 15846 at position 0, on the weights before quantisation.
const TOP_TOKENS: [u32; 17] = [
    1479, 558, 374, 594, 705, 38393, 323, 323, 566, 2677, 2677, 1899, 11, 1635, 1635, 13, 1260,
];

/// At position 9 llama.cpp puts this token only 0.03 (NEON) or 0.08 (scalar)
/// below the top one. A platform that rounds differently can choose it instead.
/// At every other position the margin is over 0.18.
const TIED: (usize, u32) = (9, 1030);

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
    let mut want = TOP_TOKENS;
    if top.get(TIED.0) == Some(&TIED.1) {
        want[TIED.0] = TIED.1;
    }
    assert_eq!(top, want);

    // The names and shapes that the profile of the F32 file has.
    let run = evidence::read(&dir).unwrap();
    assert_eq!(run.ids, ids);
    assert_eq!(run.info["architecture"], "qwen3");
    assert_eq!(run.info["mode"], "scalar-q8_0");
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

    // The kernels of this CPU give every result the same bits.
    let simd = scratch.0.join("simd");
    let args: [&Path; 2] = ["--dump-dir".as_ref(), &simd];
    let out = dump_logits_with("0", MODEL, &ids, &args);
    assert!(out.status.success(), "{out:?}");
    let isa = match std::env::consts::ARCH {
        "aarch64" => "neon",
        _ => "avx2",
    };
    let simd_run = evidence::read(&simd).unwrap();
    assert_eq!(simd_run.info["mode"], format!("{isa}-q8_0"));
    for entry in &run.dump.entries {
        let bytes = |dir: &Path| fs::read(dir.join(&entry.file)).unwrap();
        assert!(bytes(&dir) == bytes(&simd), "{} differs", entry.name);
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

fn greedy_reference(file: &str, count: usize) -> (Vec<u32>, Vec<Step>) {
    let text = fs::read_to_string(repo_root().join(file)).unwrap();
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
    assert_eq!((prompt.len(), steps.len()), (17, count));
    (prompt, steps)
}

/// Scribe's token for each step, after the prompt and the reference's tokens so
/// far.
///
/// One pass gives them all, because no logit depends on a later token
/// (`a_prefix_has_the_same_bits_alone` in `model`). While every choice agrees,
/// these are the tokens that greedy decoding gives. After a near-tie the rest is
/// still on the reference's prefix.
fn choices(model: &str, prompt: &[u32], steps: &[Step]) -> Vec<u32> {
    let tokens = steps.iter().map(|s| s.token);
    let ids: Vec<u32> = prompt.iter().copied().chain(tokens).collect();
    let top = top_tokens(&dump_logits(model, &ids, &["--all-positions".as_ref()]));
    assert_eq!(top.len(), ids.len());
    // The last choice comes after the last token of the reference.
    top[prompt.len() - 1..ids.len() - 1].to_vec()
}

#[test]
#[ignore = "needs models/Qwen3-0.6B-F32.gguf (cargo xtask reference), and --release"]
fn qwen3_continues_a_prompt_as_transformers_does() {
    let _one = one_at_a_time();
    let (prompt, steps) = greedy_reference("tools/reference/greedy/Qwen3-0.6B.txt", 64);
    let chosen = choices("Qwen3-0.6B-F32.gguf", &prompt, &steps);
    let mut equal = 0;
    for (i, (step, &got)) in steps.iter().zip(&chosen).enumerate() {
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

/// The acceptance run of the Q8_0 path (#24): 256 positions against the pinned
/// llama.cpp on the same file. Then two copies of the result that are wrong in
/// one place, which the same profile must not accept.
#[test]
#[ignore = "needs models/Qwen3-0.6B-Q8_0.gguf and its llama.cpp dump (tools/llama.cpp/README.md), and --release"]
fn qwen3_q8_0_agrees_with_llama_cpp() {
    const POSITIONS: usize = 256;
    const N_VOCAB: usize = 151_936;
    let _one = one_at_a_time();
    let published = profile::find("qwen3-0.6b-q8_0", "1").unwrap();
    let profile = Profile::parse(published.text).unwrap();
    let positions: Vec<usize> = profile.cases.iter().map(|c| c.positions).collect();
    assert_eq!(positions, [POSITIONS]);

    let ids = "tools/llama.cpp/q8_0/tokens/Qwen3-0.6B-Q8_0-256.txt";
    let ids = read_ids(&repo_root().join(ids));
    let reference = models().join("reference/llama.cpp/Qwen3-0.6B-Q8_0");
    let scratch = Scratch::new("q8_0-accept");
    let dir = scratch.0.join(POSITIONS.to_string());
    let out = dump_logits("Qwen3-0.6B-Q8_0.gguf", &ids, &["--dump-dir".as_ref(), &dir]);
    assert!(out.status.success(), "{out:?}");
    let report = accept::run(&profile, &reference, &scratch.0).unwrap();
    println!("{report}");
    assert_eq!(report.failure, None);

    let logits = |dir: &Path| evidence::read(dir).unwrap().dump.read("logits").unwrap();
    let want = logits(&reference.join(POSITIONS.to_string())).data;
    let mut got = logits(&dir).data;
    assert_eq!(got.len(), POSITIONS * N_VOCAB);
    let cosine = cosine(&want, &got);
    println!("cosine of all logits: {cosine:.6}");
    assert!(cosine >= 0.999, "{cosine}");

    // Position 100 gets the logits of position 101.
    let file = dir.join("logits.f32");
    let bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|v| v.to_le_bytes()).collect() };
    got.copy_within(101 * N_VOCAB..102 * N_VOCAB, 100 * N_VOCAB);
    fs::write(&file, bytes(&got)).unwrap();
    evidence::write_sums(&dir).unwrap();
    let report = accept::run(&profile, &reference, &scratch.0).unwrap();
    let failure = report.failure.unwrap();
    let place = (failure.tensor.as_str(), failure.position, failure.metric);
    assert_eq!(place, ("logits", Some(100), "nmse"));

    // The last row is missing.
    fs::write(&file, bytes(&got[..255 * N_VOCAB])).unwrap();
    let index = dir.join("index.tsv");
    let text = fs::read_to_string(&index).unwrap();
    let (rest, row) = text.trim_end().rsplit_once('\n').unwrap();
    assert_eq!(row, "logits\tf32\t151936,256,1,1\tlogits.f32");
    let row = "logits\tf32\t151936,255,1,1\tlogits.f32";
    fs::write(&index, format!("{rest}\n{row}\n")).unwrap();
    evidence::write_sums(&dir).unwrap();
    let refusal = accept::run(&profile, &reference, &scratch.0).unwrap_err();
    assert_eq!(
        refusal.to_string(),
        "case 256: test: logits is f32 [151936, 255, 1, 1], not f32 [151936, 256, 1, 1]"
    );
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot = |a: &[f32], b: &[f32]| -> f64 {
        a.iter()
            .zip(b)
            .map(|(a, b)| f64::from(*a) * f64::from(*b))
            .sum()
    };
    dot(a, b) / (dot(a, a) * dot(b, b)).sqrt()
}

/// The first 32 tokens are identical, with no near-tie excused. On another
/// platform the smallest margin, 0.02, can go the other way
/// (tools/llama.cpp/README.md).
#[test]
#[ignore = "needs models/Qwen3-0.6B-Q8_0.gguf, and --release. Per platform: made on arm64 macOS"]
fn qwen3_q8_0_continues_a_prompt_as_llama_cpp_does() {
    let _one = one_at_a_time();
    let (prompt, steps) = greedy_reference("tools/llama.cpp/q8_0/greedy.txt", 32);
    let want: Vec<u32> = steps.iter().map(|s| s.token).collect();
    assert_eq!(choices("Qwen3-0.6B-Q8_0.gguf", &prompt, &steps), want);
}
