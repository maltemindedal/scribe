//! Runs `scribe dump-logits` as a process on the generated model.

#![allow(
    clippy::unwrap_used,
    clippy::panic,
    reason = "test code: a failed unwrap is the test failing"
)]

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

use bench::dump::Dump;
use bench::evidence;

#[path = "../../../tools/tiny-model/reference.rs"]
mod reference;
#[path = "../../../tools/tiny-model/tiny_model.rs"]
mod tiny_model;
#[path = "../../../tools/reference/tiny-qwen3/tiny_qwen3.rs"]
mod tiny_qwen3;

use reference::{ACCEPT, ROUNDING, ids_text, misses};
use tiny_model::{HEAD_DIM, Meta, N_EMBD, N_HEAD, N_HEAD_KV, TinyModel};
use tiny_qwen3::tiny_qwen3;

/// A private directory holding `model.gguf`, removed on drop.
struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str, model: &TinyModel) -> Self {
        let name = format!("scribe-dump-logits-{}-{tag}", std::process::id());
        let dir = std::env::temp_dir().join(name);
        std::fs::create_dir(&dir).unwrap();
        std::fs::write(dir.join("model.gguf"), model.to_gguf()).unwrap();
        Scratch(dir)
    }

    fn dump(&self) -> PathBuf {
        self.0.join("dump")
    }

    fn run(&self, ids: &str) -> Output {
        self.command(ids, &self.dump()).output().unwrap()
    }

    fn command(&self, ids: &str, dump: &Path) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_scribe"));
        command
            .arg("dump-logits")
            .arg(self.0.join("model.gguf"))
            .args(["--ids", ids, "--dump-dir"])
            .arg(dump);
        command
    }

    /// Without `--dump-dir`.
    fn print(&self, args: &[&str]) -> String {
        let model = self.0.join("model.gguf");
        let args = args.iter().map(Path::new);
        let args: Vec<&Path> = [model.as_path()].into_iter().chain(args).collect();
        let out = scribe(&args);
        assert!(out.status.success(), "{out:?}");
        assert!(!self.dump().exists());
        String::from_utf8(out.stdout).unwrap()
    }

    #[track_caller]
    fn fails(&self, ids: &str, want: &str) {
        let out = self.run(ids);
        let stderr = String::from_utf8(out.stderr).unwrap();
        assert_eq!(out.status.code(), Some(1), "{stderr}");
        assert!(out.stdout.is_empty());
        assert_eq!(stderr, format!("error: {want}\n"));
        assert!(!self.dump().exists(), "a failed run left a dump");
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn scribe(args: &[&Path]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_scribe"))
        .arg("dump-logits")
        .args(args)
        .output()
        .unwrap()
}

#[test]
fn dumps_for_1_and_17_positions_match_llama_cpp() {
    for n in [1, 17] {
        let scratch = Scratch::new(&format!("match-{n}"), &TinyModel::new());
        let out = scratch.run(&ids_text(n));
        assert!(out.status.success(), "{out:?}");
        let dump = Dump::open(scratch.dump()).unwrap();

        // Every name `tools/llama.cpp/run.sh` dumps for this model.
        let mut names: BTreeSet<String> = ["result_norm", "result_output", "logits"]
            .map(String::from)
            .into();
        for part in [
            "attn_norm",
            "Qcur",
            "Kcur",
            "Vcur",
            "kqv_out",
            "attn_out",
            "ffn_inp",
            "ffn_norm",
            "ffn_gate",
            "ffn_up",
            "ffn_swiglu",
            "ffn_out",
            "l_out",
        ] {
            names.extend((0..tiny_model::N_LAYER).map(|i| format!("{part}-{i}")));
        }
        assert_eq!(dump.entries.len(), names.len());
        let dumped: BTreeSet<String> = dump.entries.iter().map(|e| e.name.clone()).collect();
        assert_eq!(dumped, names);

        assert_eq!(misses(n, ROUNDING, |name| dump.read(name).ok()), []);
    }
}

/// Every tensor of a Qwen3 pass and the evidence of the run.
#[test]
fn a_qwen3_dump_has_the_tensors_of_the_hugging_face_dumps() {
    let scratch = Scratch::new("qwen3", &tiny_qwen3());
    let mut command = scratch.command("11 48,85", &scratch.dump());
    let out = command.env("SCRIBE_FORCE_SCALAR", "1").output().unwrap();
    assert!(out.status.success(), "{out:?}");

    let run = evidence::read(scratch.dump()).unwrap();
    assert_eq!(run.ids, [11, 48, 85]);
    assert_eq!(run.info["architecture"], "qwen3");
    assert_eq!(run.info["mode"], "scalar-f32");
    let file = std::fs::read(scratch.0.join("model.gguf")).unwrap();
    assert_eq!(run.info["model_sha256"], bench::sha256::of(&file));

    let mut want = Vec::new();
    for i in 0..tiny_model::N_LAYER {
        for (part, ne) in [
            ("attn_norm", [64, 3, 1]),
            ("Qcur_proj", [12, 8, 3]),
            ("Qcur_normed", [12, 8, 3]),
            ("Kcur_proj", [12, 4, 3]),
            ("Kcur_normed", [12, 4, 3]),
            ("Vcur", [12, 4, 3]),
            ("Qcur", [12, 8, 3]),
            ("Kcur", [12, 4, 3]),
            ("kqv_out", [96, 3, 1]),
            ("attn_out", [64, 3, 1]),
            ("ffn_inp", [64, 3, 1]),
            ("ffn_norm", [64, 3, 1]),
            ("ffn_gate", [160, 3, 1]),
            ("ffn_up", [160, 3, 1]),
            ("ffn_swiglu", [160, 3, 1]),
            ("ffn_out", [64, 3, 1]),
            ("l_out", [64, 3, 1]),
        ] {
            want.push((format!("{part}-{i}"), ne));
        }
    }
    want.push(("result_norm".into(), [64, 3, 1]));
    want.push(("result_output".into(), [100, 3, 1]));
    want.push(("logits".into(), [100, 3, 1]));
    let sorted = |mut v: Vec<(String, [usize; 3])>| {
        v.sort();
        v
    };
    let got = run.dump.entries.iter();
    let got = got.map(|e| (e.name.clone(), [e.ne[0], e.ne[1], e.ne[2]]));
    assert_eq!(sorted(got.collect()), sorted(want));
}

/// The dump names the kernels that ran, and every tensor has the same bytes
/// with either.
#[test]
fn a_dump_says_which_kernels_ran() {
    let simd = match std::env::consts::ARCH {
        "aarch64" => "neon-f32",
        _ => "avx2-f32",
    };
    let scratch = Scratch::new("kernels", &tiny_qwen3());
    let run = |force_scalar: Option<&str>, mode: &str| {
        let dir = scratch.0.join(format!("{force_scalar:?}"));
        let mut command = scratch.command(&ids_text(17), &dir);
        match force_scalar {
            Some(value) => command.env("SCRIBE_FORCE_SCALAR", value),
            None => command.env_remove("SCRIBE_FORCE_SCALAR"),
        };
        let out = command.output().unwrap();
        assert!(out.status.success(), "{out:?}");
        let run = evidence::read(&dir).unwrap();
        assert_eq!(run.info["mode"], mode, "{force_scalar:?}");
        let files = run.dump.entries.iter().map(|e| e.file.clone());
        files
            .map(|file| (std::fs::read(dir.join(&file)).unwrap(), file))
            .collect::<Vec<_>>()
    };
    let scalar = run(Some("1"), "scalar-f32");
    for value in [None, Some(""), Some("0")] {
        assert!(run(value, simd) == scalar, "{value:?}: other numbers");
    }
    run(Some("true"), "scalar-f32");
}

/// The five largest logits of a row of the dump, the way they are printed.
fn line(dump: &Dump, position: usize) -> String {
    let logits = dump.read("logits").unwrap();
    let row = &logits.data[position * logits.ne[0]..][..logits.ne[0]];
    let mut top: Vec<(usize, f32)> = row.iter().copied().enumerate().collect();
    top.sort_by(|a, b| b.1.total_cmp(&a.1));
    let top = top[..5]
        .iter()
        .map(|(id, logit)| format!("\t{id}:{logit:?}"));
    format!("{position}{}\n", top.collect::<String>())
}

#[test]
fn prints_the_top_tokens_of_the_last_or_of_every_position() {
    for (tag, model) in [("print", TinyModel::new()), ("print-qwen3", tiny_qwen3())] {
        let scratch = Scratch::new(tag, &model);
        let ids = ids_text(17);
        let last = scratch.print(&["--ids", &ids]);
        let all = scratch.print(&["--all-positions", "--ids", &ids]);

        let out = scratch.run(&ids);
        let dump = Dump::open(scratch.dump()).unwrap();
        assert_eq!(last, line(&dump, 16));
        assert_eq!(all, (0..17).map(|p| line(&dump, p)).collect::<String>());
        // With a dump, the same and what was written.
        let activations = dump.entries.len() - 1;
        let wrote = format!(
            "wrote {activations} activations and logits [100 x 17] to {}\n",
            scratch.dump().display()
        );
        assert_eq!(String::from_utf8(out.stdout).unwrap(), last + &wrote);
    }
}

#[test]
fn a_closed_pipe_ends_the_command_quietly() {
    let scratch = Scratch::new("pipe", &TinyModel::new());
    let mut child = Command::new(env!("CARGO_BIN_EXE_scribe"))
        .arg("dump-logits")
        .arg(scratch.0.join("model.gguf"))
        .args(["--all-positions", "--ids", &ids_text(17)])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    drop(child.stdout.take());
    let out = child.wait_with_output().unwrap();
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert_eq!(out.status.code(), Some(0), "{stderr}");
    // Only what the run takes.
    assert_eq!(stderr.lines().count(), 1, "{stderr}");
    assert!(stderr.starts_with("memory: "), "{stderr}");
}

/// The generated model has 100 tokens, 3 layers and 4 KV heads of 12. A run
/// without a dump keeps one row of logits.
#[test]
fn the_memory_of_the_run_is_on_stderr() {
    let scratch = Scratch::new("memory", &TinyModel::new());
    let model = scratch.0.join("model.gguf");
    for (args, logits) in [(&[][..], 100 * 4), (&["--all-positions"], 17 * 100 * 4)] {
        let ids = ids_text(17);
        let mut all = vec![model.as_path(), Path::new("--ids"), Path::new(&ids)];
        all.extend(args.iter().map(Path::new));
        let out = scribe(&all);
        assert!(out.status.success(), "{out:?}");
        let stderr = String::from_utf8(out.stderr).unwrap();
        let cache = 2 * 3 * 4 * 12 * 17 * 4;
        for part in [format!("KV cache {cache}, "), format!("logits {logits}, ")] {
            assert!(stderr.contains(&part), "{stderr}");
        }
    }
}

/// The error counts the file next to the weights, as only the check on the header
/// does. It comes before the one for a missing tensor, so no weight has been read.
#[test]
fn a_run_over_the_memory_limit_is_refused_from_the_header() {
    // Wide heads on a narrow model: 4 MB of weights, and a KV cache of 54 GiB
    // for as many ids as fit in one argument.
    const HEAD: u32 = 40_000;
    const N_IDS: usize = 60_000;
    let mut m = TinyModel::new();
    for (key, value) in &mut m.meta {
        let new = match *key {
            "llama.context_length" => N_IDS as u32,
            "llama.embedding_length" => 2,
            "llama.attention.head_count" | "llama.attention.head_count_kv" => 1,
            "llama.attention.key_length" | "llama.attention.value_length" => HEAD,
            _ => continue,
        };
        *value = Meta::U32(new);
    }
    let (q, kv) = (N_HEAD * HEAD_DIM, N_HEAD_KV * HEAD_DIM);
    for w in &mut m.weights {
        for dim in &mut w.dims {
            *dim = match *dim {
                N_EMBD => 2,
                n if n == q || n == kv => u64::from(HEAD),
                n => n,
            };
        }
        w.data.resize(w.dims.iter().product::<u64>() as usize, 0.0);
    }
    m.weights[0].name = "missing".to_owned();
    let scratch = Scratch::new("limit", &m);
    let model = scratch.0.join("model.gguf");
    let file = std::fs::metadata(&model).unwrap().len();
    let ids = "0,".repeat(N_IDS);
    let out = scribe(&[&model, Path::new("--ids"), Path::new(&ids)]);
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert_eq!(out.status.code(), Some(1), "{stderr}");
    let limit = 32u64 << 30;
    let want = format!("error: the limit is {limit} bytes, and this needs ");
    assert!(stderr.starts_with(&want), "{stderr}");
    assert!(
        stderr.contains(&format!(" (file {file}, weights ")),
        "{stderr}"
    );
}

/// The ids are checked first, so an earlier dump is still whole.
#[test]
fn refused_ids_leave_an_earlier_dump_alone() {
    let scratch = Scratch::new("earlier", &TinyModel::new());
    assert!(scratch.run("5,6").status.success());
    let before = evidence::read(scratch.dump()).unwrap().sums_sha256;
    assert_eq!(scratch.run("5,100").status.code(), Some(1));
    assert_eq!(evidence::read(scratch.dump()).unwrap().sums_sha256, before);
}

#[test]
fn a_model_with_one_changed_weight_does_not_match() {
    let mut tiny = TinyModel::new();
    let w = tiny
        .weights
        .iter_mut()
        .find(|w| w.name == "blk.1.ffn_norm.weight");
    w.unwrap().data[0] *= 2.0;
    let scratch = Scratch::new("changed", &tiny);
    assert!(scratch.run(&ids_text(17)).status.success());
    let dump = Dump::open(scratch.dump()).unwrap();
    let wrong = misses(17, ACCEPT, |name| dump.read(name).ok());
    assert_eq!(wrong.first().unwrap().tensor, "l_out-1");
}

#[test]
fn model_and_token_errors_exit_1() {
    let tiny = TinyModel::new();
    Scratch::new("ids", &tiny).fails(
        "5,100",
        "token id 100 at position 1 is outside the vocabulary of 100",
    );
    Scratch::new("no-ids", &tiny).fails("", "there are no token ids");
    Scratch::new("many-ids", &tiny).fails(
        &"5,".repeat(129),
        "129 tokens from position 0 do not fit the context of 128",
    );

    let mut m = tiny.clone();
    m.weights.retain(|w| w.name != "blk.2.attn_k.weight");
    Scratch::new("missing", &m).fails("5", "tensor `blk.2.attn_k.weight` is missing");

    let mut m = tiny;
    let w = m
        .weights
        .iter_mut()
        .find(|w| w.name == "blk.0.attn_q.weight");
    w.unwrap().dims.reverse();
    Scratch::new("shape", &m).fails(
        "5",
        "tensor `blk.0.attn_q.weight` has shape [96, 64], the config needs [64, 96]",
    );
}

#[test]
fn bad_arguments_exit_1() {
    let usage =
        "usage: scribe dump-logits <MODEL> --ids <IDS> [--all-positions] [--dump-dir <DIR>]";
    for (args, want) in [
        (&[][..], usage.to_owned()),
        (&["m"], usage.to_owned()),
        (&["--ids", "1"], usage.to_owned()),
        (
            &["m", "--ids", "1", "--dump-dir"],
            format!("--dump-dir needs a value\n{usage}"),
        ),
        (
            &["m", "--ids", "1", "--dump-dir", ""],
            format!("--dump-dir needs a value\n{usage}"),
        ),
        (
            &["m", "--all-positions", "--all-positions"],
            format!("--all-positions is given twice\n{usage}"),
        ),
        (&["m", "--ids"], format!("--ids needs a value\n{usage}")),
        (&["m", "n"], format!("more than one model\n{usage}")),
        (&["m", "--x"], format!("unknown option '--x'\n{usage}")),
        (
            &["--ids", "1", "--ids", "2"],
            format!("--ids is given twice\n{usage}"),
        ),
        (
            &["m", "--ids", "1,-2", "--dump-dir", "d"],
            format!("'-2' is not a token id\n{usage}"),
        ),
    ] {
        let args: Vec<&Path> = args.iter().map(Path::new).collect();
        let out = scribe(&args);
        assert_eq!(out.status.code(), Some(1), "{args:?}");
        assert_eq!(
            String::from_utf8(out.stderr).unwrap(),
            format!("error: {want}\n")
        );
        assert!(out.stdout.is_empty());
    }
}
