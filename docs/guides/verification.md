# Verify a change

From the repository root, use Python 3.9+ and Git with `--no-lazy-fetch` support.
Plan against the integration branch before editing and again after edits.

```sh
python3 -I tools/verify_plan.py origin/main
```

This read-only command lists changes since the merge base, staged and unstaged
edits, and untracked non-ignored files. It includes both sides of renames.
Git may list touched files even if their contents match. For an ambiguous
ref use its full name. Fetch missing history separately and retry.
Review the suggestions before running them. No build, download or test runs
during planning.

The plan follows the [crate graph](../architecture/overview.md) from
`mapfile` and `kernels` to `gguf`, and includes checks for the CLI, model
fixtures and reference dumps where relevant. Manifests, shared settings and
unknown inputs widen the selection. Check callers, include paths, generated
inputs and ignored files yourself. Cargo excludes `fuzz/` and `research/`.
For planner or dependency changes run `python3 -I tools/test_verify_plan.py`
to exercise temporary Git repositories and check the map against Cargo metadata.

## Iterate in a trusted checkout

Use a separate worktree for concurrent work. Check local overrides first.
In a fresh shell in each checkout, prepare missing prerequisites on demand.
Rustup reads the pin and components from `rust-toolchain.toml`. Cargo fetches
missing crates on the first build.

```sh
unset SCRIBE_VERIFY_ARTIFACTS SCRIBE_EAGER_READ
export CARGO_TARGET_DIR="$PWD/target" SCRIBE_MODELS="$PWD/models"
export SCRIBE_VERIFY_SET=ci RUSTFLAGS='-D warnings'
export SCRIBE_VERIFY_RUN="$(date +%Y%m%d-%H%M%S)-$$"
v=.agents/skills/verify-scribe/scripts/verify.sh
rustup toolchain install
"$v" doctor
```

Keep the run ID for related steps. [The verifier](../../.agents/skills/verify-scribe/SKILL.md)
stores commands, streams and exits in `/tmp/scribe-verify/$SCRIBE_VERIFY_RUN`.
Archive them before repeating a step. Reuse compatible builds, then rerun the
tests for fresh proof. Inspect `cargo build --workspace -vv` for `Fresh` and
`Dirty`, checking flags, toolchain, sources and lockfile. A cached download
doesn't prove a test ran. [Reuse verified models](../../MODELS.md#reuse-downloads-across-worktrees)
with separate writable directories. Check fetch logs for `ok` or `fetched`
and investigate mismatches before replacing a file.

For a bug, reproduce it on a clean base and repeat on the fix with the same
arguments, fixture bytes and cache conditions. Exercise the binary with
`"$v" cli`, the affected `cargo xtask` command or a public parser call.
Compare outputs, exits and side effects. For a parser rule mutate one field
and show the test fails with the rule disabled.

## Before a PR

Keep the full [CI checks](../../.github/workflows/ci.yml) on Linux and macOS.
Run locally with the settings above, stopping on failure.

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
"$v" all
"$v" models
"$v" model-test
```

Review the [ignored tests](running-the-model-tests.md) and CI's exact filters.
Only seeded mutations use the mutation profile. For goldens run
`"$v" conformance` with `tools/requirements-gguf.txt` installed. For
[reference comparisons](../../tools/llama.cpp/README.md) run
`"$v" reference` then `cargo test -p bench -- --ignored` with dumps present.
Use a separate worktree for reference builds. The docs checker also scans
llama.cpp’s downloaded source under `tools/` and can flag upstream prose.
Report skips, including the server stub, as unverified.

[CI checks correctness](../architecture/decisions/0002-correctness-only-ci.md).
For performance changes alternate repeated warmed base and candidate runs on
one host with identical release flags, threads and fixtures. For example,
time `target/release/compare` on the same pair of dumps after building with
`cargo build --release -p bench --bin compare`. Compare outputs, keep the
existing RSS and KLD checks, and report samples, median and spread.

Give a fresh independent reviewer the issue, full base diff, revisions and
secret-free raw evidence. Ask them to test breaking inputs, repeat the decisive
check and inspect counts, skips, cache reuse and missing coverage. Reproduce
findings, repeat review after substantial fixes and report remaining gaps.
