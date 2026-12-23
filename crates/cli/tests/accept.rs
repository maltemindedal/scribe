//! Runs `scribe dump-logits` on the generated model and puts the result
//! through the gate of the profile `tiny-llama-f32` version 1, which is for the
//! scalar kernels.

#![allow(
    clippy::unwrap_used,
    reason = "test code: a failed unwrap is the test failing"
)]

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use bench::accept::{self, Refusal, Report};
use bench::evidence;
use bench::profile::{self, Profile};

#[path = "../../../tools/tiny-model/tiny_model.rs"]
mod tiny_model;

use tiny_model::TinyModel;

const NAME: &str = "tiny-llama-f32";
const VERSION: &str = "1";

/// A private directory with one dump per case of the profile, removed on drop.
struct Dumps(PathBuf);

impl Drop for Dumps {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// The compiled path can name another worktree that shares the target
/// directory, so use the one Cargo sets for this run.
fn repo_root() -> PathBuf {
    std::env::var_os("CARGO_MANIFEST_DIR")
        .map_or_else(|| env!("CARGO_MANIFEST_DIR").into(), PathBuf::from)
        .join("../..")
}

fn reference() -> PathBuf {
    repo_root().join("tools/tiny-model/reference")
}

fn the_profile() -> Profile {
    Profile::parse(profile::find(NAME, VERSION).unwrap().text).unwrap()
}

impl Dumps {
    fn new(tag: &str, model: &TinyModel) -> Dumps {
        Dumps::with_force_scalar("1", tag, model)
    }

    /// With this value of `SCRIBE_FORCE_SCALAR`.
    fn with_force_scalar(value: &str, tag: &str, model: &TinyModel) -> Dumps {
        let name = format!("scribe-accept-{}-{tag}", std::process::id());
        let dir = std::env::temp_dir().join(name);
        fs::create_dir(&dir).unwrap();
        let file = dir.join("model.gguf");
        fs::write(&file, model.to_gguf()).unwrap();
        for case in the_profile().cases {
            let n = case.positions.to_string();
            let ids = fs::read_to_string(reference().join(&n).join("tokens.txt")).unwrap();
            let out = Command::new(env!("CARGO_BIN_EXE_scribe"))
                .env("SCRIBE_FORCE_SCALAR", value)
                .arg("dump-logits")
                .arg(&file)
                .args(["--ids", &ids, "--dump-dir"])
                .arg(dir.join(&n))
                .output()
                .unwrap();
            assert!(out.status.success(), "{out:?}");
        }
        Dumps(dir)
    }

    fn accept(&self) -> Result<Report, Refusal> {
        accept::run(&the_profile(), &reference(), &self.0)
    }
}

/// The model with one weight of layer 1 doubled.
fn changed() -> TinyModel {
    let mut tiny = TinyModel::new();
    let w = tiny
        .weights
        .iter_mut()
        .find(|w| w.name == "blk.1.ffn_norm.weight");
    w.unwrap().data[0] *= 2.0;
    tiny
}

#[test]
fn the_forward_pass_is_accepted_by_tiny_llama_f32_version_1() {
    let report = Dumps::new("pass", &TinyModel::new()).accept().unwrap();
    println!("{report}");
    assert_eq!(report.failure, None);
}

#[test]
fn a_model_with_other_weights_is_refused_before_scoring() {
    let refusal = Dumps::new("weights", &changed()).accept().unwrap_err();
    assert_eq!((refusal.case, refusal.side), (1, "test"));
    assert!(refusal.reason.starts_with("model_sha256 is `"), "{refusal}");
}

/// The numbers are the same, but the profile was not calibrated for them.
#[test]
fn a_dump_of_the_simd_kernels_is_refused() {
    let dumps = Dumps::with_force_scalar("0", "simd", &TinyModel::new());
    let refusal = dumps.accept().unwrap_err();
    let isa = match std::env::consts::ARCH {
        "aarch64" => "neon",
        _ => "avx2",
    };
    let want = format!("case 1: test: mode is `{isa}-f32`, not `scalar-f32`");
    assert_eq!(refusal.to_string(), want);
}

/// The same wrong results, passed off as those of the right file, so that only
/// the bounds can catch them.
#[test]
fn a_wrong_result_fails_at_the_layer_that_is_wrong() {
    let dumps = Dumps::new("result", &changed());
    for case in the_profile().cases {
        let dir = dumps.0.join(case.positions.to_string());
        let info = fs::read_to_string(dir.join("BUILD_INFO")).unwrap();
        let info: String = info
            .lines()
            .filter(|l| !l.starts_with("model_sha256="))
            .map(|l| format!("{l}\n"))
            .collect();
        let sha256 = "c70a6234f0f55b366105346fa5287993a20ef948cfcb7bcc4b8eb8a4170d9c1c";
        fs::write(
            dir.join("BUILD_INFO"),
            format!("{info}model_sha256={sha256}\n"),
        )
        .unwrap();
        evidence::write_sums(&dir).unwrap();
    }
    let failure = dumps.accept().unwrap().failure.unwrap();
    assert_eq!((failure.case, failure.layer), (1, Some(1)), "{failure}");
    assert_eq!(
        (failure.tensor.as_str(), failure.metric),
        ("l_out-1", "nmse")
    );
}
