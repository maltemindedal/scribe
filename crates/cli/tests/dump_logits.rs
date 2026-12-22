//! Runs `scribe dump-logits` as a process on the generated model.

#![allow(
    clippy::unwrap_used,
    clippy::panic,
    reason = "test code: a failed unwrap is the test failing"
)]

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use bench::dump::Dump;

#[path = "../../../tools/tiny-model/reference.rs"]
mod reference;
#[path = "../../../tools/tiny-model/tiny_model.rs"]
mod tiny_model;

use reference::{ACCEPT, ROUNDING, ids_text, misses};
use tiny_model::TinyModel;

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
        scribe(&[
            self.0.join("model.gguf").as_path(),
            Path::new("--ids"),
            Path::new(ids),
            Path::new("--dump-dir"),
            &self.dump(),
        ])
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
    let usage = "usage: scribe dump-logits <MODEL> --ids <IDS> --dump-dir <DIR>";
    for (args, want) in [
        (&[][..], usage.to_owned()),
        (&["m", "--ids", "1"], usage.to_owned()),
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
