//! `cargo xtask reference`: the Hugging Face float32 reference of Qwen3-0.6B
//! (#20). It checks the pinned checkpoint and then runs the scripts in
//! `tools/reference`, which need torch and transformers.

use std::path::{Path, PathBuf};
use std::process::Command;

use crate::fetch;
use crate::manifest::{self, Model};

const CHECKPOINT: &str = "Qwen3-0.6B-bf16";
const GGUF: &str = "Qwen3-0.6B-F32.gguf";
const DUMPS: &str = "reference/hf/Qwen3-0.6B";
/// One run each. The first three are the ids that llama.cpp runs too.
const TOKENS: [&str; 4] = [
    "tools/llama.cpp/tokens/Qwen3-0.6B-Q8_0-1.txt",
    "tools/llama.cpp/tokens/Qwen3-0.6B-Q8_0-17.txt",
    "tools/llama.cpp/tokens/Qwen3-0.6B-Q8_0-128.txt",
    "tools/reference/tokens/Qwen3-0.6B-1000.txt",
];

pub fn run(args: &[&str], root: &Path, models: &Path) -> Result<(), String> {
    let python = parse(args)?;
    let pins = pins()?;
    // Only the config is ever downloaded here.
    let curl = |url: &str, part: &Path| fetch::curl(url, part, pins.1.size);
    generate(&python, root, models, &pins, &curl)
}

fn parse(args: &[&str]) -> Result<PathBuf, String> {
    match args {
        [] => Ok("python3".into()),
        ["--python", path] if !path.is_empty() => Ok(path.into()),
        _ => Err("usage: cargo xtask reference [--python PATH]".to_owned()),
    }
}

/// The checkpoint, and the `config.json` of the same commit. The config is not
/// in `models.toml`, because only this command reads it.
fn pins() -> Result<(Model, Model), String> {
    let checkpoint = manifest::parse(manifest::MANIFEST)?
        .into_iter()
        .find(|m| m.name == CHECKPOINT)
        .ok_or_else(|| format!("models.toml has no {CHECKPOINT}"))?;
    let config = Model {
        file: "config.json".to_owned(),
        dest: "Qwen3-0.6B-config.json".to_owned(),
        sha256: "660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd".to_owned(),
        size: 726,
        ..checkpoint.clone()
    };
    Ok((checkpoint, config))
}

/// Writes the GGUF, checks it, and dumps every run. The first error stops it.
fn generate(
    python: &Path,
    root: &Path,
    models: &Path,
    (checkpoint, config): &(Model, Model),
    download: fetch::Downloader,
) -> Result<(), String> {
    let weights = models.join(&checkpoint.dest);
    if !weights.exists() {
        return Err(format!(
            "{} is missing; run `cargo xtask models fetch --set all`",
            weights.display()
        ));
    }
    println!("checking {} ({} bytes)", checkpoint.dest, checkpoint.size);
    fetch::verify(&weights, checkpoint)?;
    fetch::ensure(models, config, download, None)?;

    let script = |name: &str, outputs: &[PathBuf]| {
        let status = Command::new(python)
            .arg("-I")
            .arg(root.join("tools/reference").join(name))
            .args([&weights, &models.join(&config.dest)])
            .args(outputs)
            .env("HF_HUB_OFFLINE", "1")
            .status()
            .map_err(|e| format!("cannot run {}: {e}", python.display()))?;
        match status.success() {
            true => Ok(()),
            false => Err(format!("{name} failed with {status}")),
        }
    };
    let gguf = [models.join(GGUF)];
    script("export_gguf.py", &gguf)?;
    script("check_gguf.py", &gguf).map_err(|e| match std::fs::remove_file(&gguf[0]) {
        Ok(()) => format!("{e}; deleted {GGUF}"),
        Err(io) => format!("{e}; cannot delete {GGUF}: {io}"),
    })?;
    let mut dumps = vec![models.join(DUMPS)];
    dumps.extend(TOKENS.iter().map(|ids| root.join(ids)));
    script("hf_dump.py", &dumps)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn python_is_python3_unless_given() {
        assert_eq!(parse(&[]), Ok("python3".into()));
        assert_eq!(parse(&["--python", "a b"]), Ok("a b".into()));
        for bad in [
            &["--python"][..],
            &["--python", ""],
            &["x"],
            &["--length", "1"],
        ] {
            assert!(parse(bad).is_err(), "{bad:?}");
        }
    }

    /// The commit is that of the checkpoint, so the two files belong together.
    #[test]
    fn the_config_comes_from_the_commit_of_the_checkpoint() {
        let (checkpoint, config) = pins().unwrap();
        assert_eq!(checkpoint.dest, "Qwen3-0.6B-bf16.safetensors");
        assert_eq!(
            config.url(),
            "https://huggingface.co/Qwen/Qwen3-0.6B/resolve/c1899de289a04d12100db370d81485cdf75e47ca/config.json"
        );
    }

    /// A private directory with a stand-in for Python that logs its arguments
    /// and fails when they contain `$FAIL`.
    struct Scratch(PathBuf);

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    impl Scratch {
        fn new(name: &str, fail: &str) -> Scratch {
            let name = format!("xtask-reference-{name}-{}", std::process::id());
            let dir = std::env::temp_dir().join(name);
            fs::create_dir_all(dir.join("models")).unwrap();
            let log = dir.join("log");
            let script = format!(
                "#!/bin/sh\necho \"offline=$HF_HUB_OFFLINE $*\" >> '{}'\ncase \"$*\" in *{fail}*) exit 3;; esac\n",
                log.display()
            );
            // A child writes it. If this process did, a child that another test
            // starts could hold it open, and Linux would not run it.
            let write = "printf %s \"$1\" > \"$2\" && chmod 700 \"$2\"";
            let mut sh = Command::new("sh");
            sh.args(["-c", write, "sh", &script])
                .arg(dir.join("python"));
            assert!(sh.status().unwrap().success());
            Scratch(dir)
        }

        fn model(&self, dest: &str) -> Model {
            let (checkpoint, _) = pins().unwrap();
            Model {
                dest: dest.to_owned(),
                size: 3,
                // Of `abc`.
                sha256: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
                    .to_owned(),
                ..checkpoint
            }
        }

        fn run(&self) -> Result<(), String> {
            let pins = (self.model("weights"), self.model("config"));
            let download = |_: &str, dest: &Path| fs::write(dest, "abc").map_err(|e| e.to_string());
            let python = self.0.join("python");
            let models = self.0.join("models");
            generate(&python, Path::new("ROOT"), &models, &pins, &download)
        }

        fn log(&self) -> String {
            fs::read_to_string(self.0.join("log")).unwrap_or_default()
        }
    }

    #[test]
    fn it_exports_checks_and_dumps_in_that_order() {
        let s = Scratch::new("order", "never");
        fs::write(s.0.join("models/weights"), "abc").unwrap();
        s.run().unwrap();
        assert!(s.0.join("models/config").is_file());
        let m = s.0.join("models").display().to_string();
        let tools = "offline=1 -I ROOT/tools/reference";
        let llama_cpp = "ROOT/tools/llama.cpp/tokens/Qwen3-0.6B-Q8_0";
        assert_eq!(
            s.log(),
            format!(
                "{tools}/export_gguf.py {m}/weights {m}/config {m}/Qwen3-0.6B-F32.gguf\n\
                 {tools}/check_gguf.py {m}/weights {m}/config {m}/Qwen3-0.6B-F32.gguf\n\
                 {tools}/hf_dump.py {m}/weights {m}/config {m}/reference/hf/Qwen3-0.6B \
                 {llama_cpp}-1.txt {llama_cpp}-17.txt {llama_cpp}-128.txt \
                 ROOT/tools/reference/tokens/Qwen3-0.6B-1000.txt\n"
            )
        );
    }

    #[test]
    fn a_missing_or_other_checkpoint_is_refused_before_python_runs() {
        let s = Scratch::new("checkpoint", "never");
        let missing = s.run().unwrap_err();
        assert!(missing.contains("models fetch --set all"), "{missing}");
        fs::write(s.0.join("models/weights"), "abd").unwrap();
        let other = s.run().unwrap_err();
        assert!(other.starts_with("checksum mismatch"), "{other}");
        assert_eq!(s.log(), "");
    }

    /// The export and its check read the same config, so neither would notice.
    #[test]
    fn another_config_is_refused_before_python_runs() {
        let s = Scratch::new("config", "never");
        fs::write(s.0.join("models/weights"), "abc").unwrap();
        fs::write(s.0.join("models/config"), "abd").unwrap();
        let error = s.run().unwrap_err();
        assert!(error.starts_with("checksum mismatch"), "{error}");
        assert_eq!(s.log(), "");
    }

    #[test]
    fn a_script_that_fails_stops_the_rest() {
        let s = Scratch::new("fails", "check_gguf");
        fs::write(s.0.join("models/weights"), "abc").unwrap();
        fs::write(s.0.join("models").join(GGUF), "wrong").unwrap();
        let error = s.run().unwrap_err();
        assert!(error.starts_with("check_gguf.py failed"), "{error}");
        assert_eq!(s.log().lines().count(), 2);
        // A file that failed its check must not look usable.
        assert!(!s.0.join("models").join(GGUF).exists());
    }
}
