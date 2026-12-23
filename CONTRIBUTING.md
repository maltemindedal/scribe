# Contributing to Scribe

Documentation lives in [`docs/`](docs/README.md); the
[architecture overview](docs/architecture/overview.md) and the
[decision records](docs/architecture/decisions/) explain why the code is
shaped the way it is.

Everyone taking part in Scribe is expected to follow the
[Code of Conduct](CODE_OF_CONDUCT.md).

## Development setup

Install Git and [rustup](https://rustup.rs), then clone and build:

```sh
git clone https://github.com/maltemindedal/scribe
cd scribe
rustup toolchain install
cargo build --locked --workspace
```

`rustup toolchain install` with no arguments installs the toolchain pinned in
[`rust-toolchain.toml`](rust-toolchain.toml) (Rust 1.99.1 with `rustfmt` and
`clippy`). `gguf` depends on `kernels` and on `mapfile`, and `mapfile`
depends on `memmap2`. The first build downloads `memmap2` and `libc`.
The tests of `scribe info`, of `bench` and of the
[tokenizer goldens](docs/tokenizer.md) also need `python3`, without packages.
`verify.sh all` and `verify.sh pr` need `curl` 8.4.0 or later, even when they
download nothing.
[Getting started](docs/getting-started.md) walks through each step with the
expected output.

## Verification commands

Use [verify-scribe](.agents/skills/verify-scribe/SKILL.md) from the repository root.

```sh
verify=.agents/skills/verify-scribe/scripts/verify.sh
cargo fetch --locked
"$verify" all
"$verify" models  # once per checkout if the CI files are missing
"$verify" pr
```

After provisioning Rust and Cargo dependencies, `all` works offline. It
runs workspace tests, real CLI checks, isolated fixtures and the server
stub. Report the expected server skip until #36 lands. It omits formatting,
Clippy, warnings enforcement, model downloads, real-model tests, Python
conformance and llama.cpp.

**Before opening a PR, run `pr`.** It requires the four local CI files
(about 810 MB). See [model setup](MODELS.md) to reuse verified downloads.
A missing file, missing test result or unexpected skip fails verification.
[CI](.github/workflows/ci.yml) runs the same phases on x86-64 Linux and
arm64 macOS for PRs and pushes to main, with warnings denied and locked builds.

1. `ci-checks` runs formatting, Clippy, workspace tests, CLI checks and
   the isolated fetch and evidence fixtures. Run `"$verify" model-fixture`
   to check the verifier without models.
2. After these pass, CI restores its model cache. `ci-models` can fetch
   missing files. Both it and local `pr` verify hashes and reuse, require
   all twelve model results including the optimized mutation run, and check
   residency per storage mode with a failing eager-read control. For focused commands see
   [Running the model tests](docs/guides/running-the-model-tests.md).

The merge-method check runs separately. The verifier prints its private
evidence path. Report failures and skips, including which platform you ran.

### Crate boundaries and critical requirements

```sh
cargo test --locked -p xtask --test lint_policy
```

This also runs in `cargo test --workspace`. It needs no network after
`cargo fetch --locked`, and it checks two things:

- **Boundaries.** The manifest of every workspace member and Cargo's resolved
  graph match the lists in
  [`lint_policy.rs`](crates/xtask/tests/lint_policy.rs), and the
  [boundaries](docs/architecture/overview.md#boundaries-enforced-in-code) hold.
  To add a dependency, add it to `ALLOWED`. When it comes from crates.io, add a
  line to `THIRD_PARTY` too, with every package it brings in.
- **Requirements.** [`requirements.toml`](crates/xtask/requirements.toml) lists
  critical rules with their issue, their owner, a test that accepts correct
  input and a test that rejects wrong input. The check runs those tests and
  requires each to pass. A test that is missing, renamed or ignored fails it. A
  `planned` rule names no tests and is never reported as verified. The comment
  at the top of the file describes each key.

## Scheduled checks

The [weekly workflow](.github/workflows/scheduled.yml) checks correctness
on standard Linux runners. It records versions, seeds and diagnostics in
job logs. It uploads no artifacts and uses no model cache. Performance
stays off shared CI under [ADR 0002](docs/architecture/decisions/0002-correctness-only-ci.md).

- Test current stable with `RUSTUP_TOOLCHAIN=stable RUSTFLAGS="-D warnings" "$verify" test`.
- With the workflow's dated nightly, run `cargo miri test --locked -p kernels --lib`
  for block casts. For bounded fuzzing, use the commands of the workflow's fuzz
  step. It copies the synthetic files `minimal` and `types` from
  `fuzz/corpus/parse/` into a fresh corpus and fuzzes for 120 seconds. It prints
  its seed, which is the run number times 100 plus the attempt. The same seed
  does not repeat a run exactly. To repeat a failure, write the bytes that the
  log lists under `std::fmt::Debug` to a file, for example with
  `python3 -c 'open("input", "wb").write(bytes([...]))'`,
  and run `cargo fuzz run parse input`.
- In a fresh checkout with CMake, C++17 and
  [gguf 0.19.0](tools/requirements-gguf.txt) installed, repeat the sequence
  below. `oracle` checks the Qwen card independently, then runs the pinned
  llama.cpp reference with generated inputs, including self-comparison,
  perturbation and a deterministic rerun. It uses a local Qwen file or
  fetches that pin into private scratch space. It excludes tiny-llamas
  and the committed reference inputs pending [#91](https://github.com/maltemindedal/scribe/issues/91).
  Full local `conformance` and `reference` remain optional.
- Run `cargo audit` and `cargo audit --file fuzz/Cargo.lock` with the pinned
  cargo-audit version. The licence job diffs Cargo metadata against the
  [declared licences](.github/rust-licences.tsv). Review changes before
  updating this inventory. It records declarations only and grants no permissions.

```sh
"$verify" test
"$verify" oracle
cargo run --locked -p xtask -- docs-check
"$verify" test
```

## Working in parallel

- **One worktree or clone per task.** Give each its own branch, target directory
  and models directory. The defaults do that. A shared
  [target directory](docs/reference/configuration.md#target-directory) can run a
  program that was built from another worktree. To share downloads, use the
  [model cache](MODELS.md#reuse-downloads-across-worktrees), not `SCRIBE_MODELS`.
- **Leave other work alone.** Do not stash, discard or overwrite changes that are
  not yours. The stash is shared by all worktrees of a repository.
- **One owner per shared file.** Before you start, agree which task edits a file
  that several need, such as `Cargo.lock`, `lint_policy.rs`, `AGENTS.md` or the
  verifier. Another task that needs a change there keeps it to its own lines and
  says so in its PR. The PR that merges last rebases, and brings the shared text
  up to date with what has landed.

## Changing a policy, a pin or a threshold

These decide what the other checks accept, so a green run does not show that such
a change is right. This covers the lints and lists in `lint_policy.rs` and
`clippy.toml`, `requirements.toml`, every pinned version or hash, and every
bound that a test or acceptance profile compares with.

The PR states the old and the new value, the reason, and the evidence: for a
threshold, the measured value and a wrong result that the new bound still
rejects. The reviewer checks that

- the change is needed, and is not there to make a failing check pass;
- the check still fails for a wrong input, with the run shown in the PR;
- a new entry in `ALLOWED` or `THIRD_PARTY` is as narrow as it can be, and a new
  exception to a boundary says why;
- a removed or `planned` requirement did not lose a working test.

[Changing a pin](MODELS.md#changing-a-pin) has the steps for a model,
[changing a version](tools/reference/README.md#changing-a-version) those for the
Hugging Face reference, and [adding a profile](tools/llama.cpp/README.md#adding-a-profile)
those for an acceptance bound. A published profile never changes.

## Test layout

| Location | Scope |
| --- | --- |
| `crates/*/src/**` `#[cfg(test)]` modules | Unit tests next to the code under test |
| `crates/*/tests/` | Integration tests against the crate's public API |
| `#[ignore]` tests | Tests that need real model files from `models/` |

The GGUF parser's strictness tests in
[`crates/gguf/tests/strictness.rs`](crates/gguf/tests/strictness.rs) build a
valid file and change exactly one thing, so each test proves which rule
rejects it. Follow the same pattern for new validation rules.

## Conventions

- **`unsafe` stays confined.** Do not add `unsafe` outside `kernels` and
  `mapfile`. The workspace lints forbid it in every other crate, so
  `#[allow(unsafe_code)]` there is a compile error; see
  the [architecture overview](docs/architecture/overview.md#boundaries-enforced-in-code).
- **Keep crate boundaries.** Each crate's doc comment states what it owns;
  keep code inside those boundaries. `kernels`, `mapfile` and `gguf` have their
  own rules in an `AGENTS.md`.
- **No model files in git.** `/models/` and `*.gguf` are gitignored.
- **The code is the source of truth for docs.** When documentation and
  behaviour disagree, fix the documentation. Document only what is built;
  link planned work to the roadmap.
- **Commit messages are `type(scope): subject`.** The type is one of `feat`,
  `fix`, `docs`, `test`, `perf`, `refactor`, `ci`, `build`, `chore` or
  `bench`. The scope is optional and names a crate or area, such as
  `docs(gguf): quote the mutation-profile test command`. Add `!` before the
  colon for a breaking change. The body says why.

## Issues and pull requests

The [roadmap issue](https://github.com/maltemindedal/scribe/issues/1) lists
every planned issue, grouped by milestone, with a suggested order. Issue
labels:

| Label | Meaning |
| --- | --- |
| `ready-for-agent` | Fully specified and ready to pick up. |
| `ready-for-human` | Needs a person to implement it. |
| `needs-decision` | Needs a maintainer decision before work can start. |
| `blocked` | Waits for another issue or an external dependency. |
| `needs-triage` | The maintainer has not evaluated it yet. |
| `needs-info` | Waits for more information from the reporter. |
| `priority: high`, `priority: medium`, `priority: low` | How soon to do it. |
| `wontfix` | Will not be worked on. |
| `bug`, `enhancement`, `documentation`, `security` | What kind of issue it is. |

_As of 2026-12; source of truth: the repository's
[label list](https://github.com/maltemindedal/scribe/labels). Milestones are
GitHub milestones, not labels._

Pull requests follow the
[pull request template](.github/pull_request_template.md): say what changed
and why, link the issue with `Closes #N`, and tick the verification commands. The pull request body must also have a
`## Merge method` section, and `cargo xtask pr-check` enforces it in CI.
The section starts with `merge`, `squash` or `rebase`, then the reason. A
squash also carries a `Squash message:` line followed by a fenced block that
holds the squash commit's message in the commit format. A body edit re-runs the
check.

Report security issues privately, as described in [SECURITY.md](SECURITY.md).

## Licence

Scribe is licensed under the [MIT licence](LICENSE).
