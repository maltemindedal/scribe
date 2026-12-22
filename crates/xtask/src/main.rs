//! Developer tasks, run as `cargo xtask <task>`.
//!
//! Today: `cargo xtask models fetch`, which downloads the pinned test
//! models listed in `models.toml` into `models/` and verifies
//! their SHA-256; `cargo xtask docs-check [root]`, which checks the prose
//! against the code (see `docs.rs`); `cargo xtask pr-check`, which checks
//! a pull request's merge-method section; and `cargo xtask reference`, which
//! writes the Hugging Face reference dumps (see `reference.rs`).
#![forbid(unsafe_code)]

mod docs;
mod fetch;
mod manifest;
mod pr_check;
mod reference;
mod sha256;

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use manifest::Set;

const HELP: &str = "\
Usage: cargo xtask models fetch [--set ci|all] [--cache-dir DIR]
       cargo xtask docs-check [root]
       cargo xtask pr-check --base SHA --head SHA [--body-file PATH]
       cargo xtask reference [--python PATH]

Downloads the pinned test models into models/ (or $SCRIBE_MODELS) and
verifies size and SHA-256. Files that are already present and valid are
left alone. With --cache-dir, link missing files from a private cache
keyed by the manifest SHA-256. Keep a separate models directory per worktree.

docs-check fails when prose restates a fact outside its owner, names
dependencies Cargo does not have, or miscounts the ignored tests. root
defaults to the repository root.

Options:
  --set ci|all     ci: the four GGUF files CI uses (default)
                   all: ci plus the large reference models
  --cache-dir DIR  Share verified model downloads across worktrees
  -h, --help       Print help

pr-check fails (exit 1, one line per error) unless the pull request body has
a `## Merge method` section that names merge, squash or rebase, gives a
reason, and fits the commits in base..head. The body is read from
--body-file, else from $PR_BODY.

reference runs Qwen3-0.6B in Hugging Face transformers and writes its
activations to models/reference/hf/, and the same weights as an F32 GGUF.
It needs `models fetch --set all` and a Python with the packages in
tools/reference/requirements.txt (--python, default python3).
";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    match args.as_slice() {
        [] | ["-h" | "--help"] => {
            print!("{HELP}");
            ExitCode::SUCCESS
        }
        ["models", "fetch", rest @ ..] => match parse_fetch(rest).and_then(run_fetch) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::FAILURE
            }
        },
        ["docs-check", rest @ ..] if rest.len() <= 1 => {
            let root = rest.first().map_or_else(repo_root, PathBuf::from);
            match docs::run(&root) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("error: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        ["pr-check", rest @ ..] => run_pr_check(rest),
        ["reference", rest @ ..] => match reference::run(rest, &repo_root(), &models_dir()) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::FAILURE
            }
        },
        _ => {
            eprintln!("error: unrecognised arguments\n\n{HELP}");
            ExitCode::from(2)
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
struct FetchOptions {
    set: Set,
    cache_dir: Option<PathBuf>,
}

fn parse_fetch(args: &[&str]) -> Result<FetchOptions, String> {
    let mut set = None;
    let mut cache_dir = None;
    for pair in args.chunks(2) {
        match pair {
            ["--set", value] if set.is_none() => {
                set = Some(match *value {
                    "ci" => Set::Ci,
                    "all" => Set::All,
                    other => return Err(format!("unknown set `{other}` (expected ci or all)")),
                });
            }
            ["--cache-dir", path]
                if cache_dir.is_none() && !path.is_empty() && !path.starts_with("--") =>
            {
                cache_dir = Some(PathBuf::from(path));
            }
            _ => return Err(format!("unrecognised arguments\n\n{HELP}")),
        }
    }
    Ok(FetchOptions {
        set: set.unwrap_or(Set::Ci),
        cache_dir,
    })
}

fn run_pr_check(args: &[&str]) -> ExitCode {
    let result = parse_pr_check(args).and_then(|(base, head, body_file)| {
        let body = match body_file {
            Some(path) => {
                std::fs::read_to_string(&path).map_err(|e| format!("cannot read {path}: {e}"))?
            }
            None => std::env::var("PR_BODY").unwrap_or_default(),
        };
        let (commits, added_md_lines) = pr_check::gather(&base, &head)?;
        Ok(pr_check::check(&body, &commits, &added_md_lines))
    });
    match result {
        Ok(errors) if errors.is_empty() => {
            println!("pr-check: ok");
            ExitCode::SUCCESS
        }
        Ok(errors) => {
            for error in errors {
                eprintln!("pr-check: {error}");
            }
            ExitCode::FAILURE
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::from(2)
        }
    }
}

/// `--base SHA --head SHA [--body-file PATH]`, in any order.
fn parse_pr_check(args: &[&str]) -> Result<(String, String, Option<String>), String> {
    let (mut base, mut head, mut body_file) = (None, None, None);
    let mut it = args.iter();
    while let Some(&flag) = it.next() {
        let slot = match flag {
            "--base" => &mut base,
            "--head" => &mut head,
            "--body-file" => &mut body_file,
            other => return Err(format!("unrecognised argument `{other}`\n\n{HELP}")),
        };
        *slot = Some(
            it.next()
                .ok_or(format!("{flag} needs a value"))?
                .to_string(),
        );
    }
    match (base, head) {
        (Some(base), Some(head)) => Ok((base, head, body_file)),
        _ => Err(format!("pr-check needs --base and --head\n\n{HELP}")),
    }
}

/// `$SCRIBE_MODELS`, else `models/` at the repository root.
///
/// The model tests in `crates/gguf/tests` and `crates/bench/tests` find the
/// same default from the same variable, so the two agree under Cargo.
fn models_dir() -> PathBuf {
    match std::env::var_os("SCRIBE_MODELS") {
        Some(dir) => PathBuf::from(dir),
        None => repo_root().join("models"),
    }
}

/// The checkout this process works on.
///
/// Cargo sets `CARGO_MANIFEST_DIR` for `cargo run` and `cargo test`. The
/// compiled value can name another worktree: with a shared target directory,
/// Cargo reuses a program that was built there. It is only the fallback for a
/// program started without Cargo, or by another package's program, whose
/// variable does not lead to a checkout.
fn repo_root() -> PathBuf {
    std::env::var_os("CARGO_MANIFEST_DIR")
        .map(|dir| PathBuf::from(dir).join("../.."))
        .filter(|root| root.join("crates/xtask/Cargo.toml").is_file())
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../.."))
}

fn run_fetch(options: FetchOptions) -> Result<(), String> {
    let models = manifest::parse(manifest::MANIFEST)?;
    let dir = models_dir();
    let cache = options
        .cache_dir
        .as_deref()
        .map(|root| fetch::cache_dir(root, manifest::MANIFEST))
        .transpose()?;
    let mut failures = 0;
    for model in manifest::select(&models, options.set) {
        println!("checking {} ({} bytes)", model.dest, model.size);
        let curl = |url: &str, part: &Path| fetch::curl(url, part, model.size);
        match fetch::ensure(&dir, model, &curl, cache.as_deref()) {
            Ok(fetch::Outcome::Present) => println!("ok       {} (already present)", model.dest),
            Ok(fetch::Outcome::Downloaded) => println!("fetched  {}", model.dest),
            Err(e) => {
                eprintln!("FAILED   {}: {e}", model.dest);
                failures += 1;
            }
        }
    }
    if failures > 0 {
        return Err(format!("{failures} model(s) failed"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_defaults_to_ci_and_rejects_unknown() {
        assert_eq!(
            parse_fetch(&[]),
            Ok(FetchOptions {
                set: Set::Ci,
                cache_dir: None
            })
        );
        assert_eq!(
            parse_fetch(&["--set", "all", "--cache-dir", "my cache"]),
            Ok(FetchOptions {
                set: Set::All,
                cache_dir: Some("my cache".into())
            })
        );
        assert!(parse_fetch(&["--set", "huge"]).is_err());
        assert!(parse_fetch(&["--bogus"]).is_err());
        assert!(parse_fetch(&["--cache-dir"]).is_err());
        assert!(parse_fetch(&["--cache-dir", ""]).is_err());
        assert!(parse_fetch(&["--cache-dir", "a", "--cache-dir", "b"]).is_err());
    }

    #[test]
    fn pr_check_takes_base_and_head_in_any_order() {
        let parsed = parse_pr_check(&["--head", "h", "--base", "b", "--body-file", "f"]);
        assert_eq!(parsed, Ok(("b".into(), "h".into(), Some("f".into()))));
        assert!(parse_pr_check(&["--base", "b"]).is_err());
        assert!(parse_pr_check(&["--base", "b", "--head"]).is_err());
        assert!(parse_pr_check(&["--base", "b", "--head", "h", "--x"]).is_err());
    }
}
