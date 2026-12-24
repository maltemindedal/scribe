# Scribe

Unix only. For crate responsibilities and dependencies, use the
[architecture overview](docs/architecture/overview.md#crates).
Before editing `crates/gguf`, `crates/kernels` or `crates/mapfile`, read
that crate's `AGENTS.md`.

## Verify from the root

Use the toolchain in `rust-toolchain.toml`. Run `cargo fetch --locked` first.
Keep a separate target directory per worktree and use an absolute path for
`SCRIBE_MODELS` if set.

- Routine check, offline after setup: `.agents/skills/verify-scribe/scripts/verify.sh all`.
  Report failures and skips, including the expected server skip (#36).
- Before opening a PR run `.agents/skills/verify-scribe/scripts/verify.sh pr`.
  This adds formatting, Clippy, warnings as errors and real model checks.
  Every step must run. Provision missing CI files with the same script's
  `models` command. Python conformance and llama.cpp have separate modes.
- For focused checks see [CONTRIBUTING.md](CONTRIBUTING.md#verification-commands)
  and the [verifier](.agents/skills/verify-scribe/SKILL.md).

## Boundaries

- Only `kernels` and `mapfile` may use `unsafe`, behind safe functions.
  New crates inherit workspace lints and forbid unsafe code. For a lint
  exception use `#[expect(lint, reason = "...")]` on the smallest item.
  Integration tests can allow unwrap, expect and panic with a reason.
- Default to `GgufFile::open` for owned weights. Use `GgufHeader` for inspection.
  Use `GgufFile::map` only if nobody can write or truncate the file. Document
  that guarantee at non-test calls. Avoid `map_if_safe`
  ([ADR 0005](docs/architecture/decisions/0005-owned-weight-storage.md)).
  Never commit models.
- Keep HTTP and JSON out of `engine`. Only `server` may use `serde_json`.
  Only `cli` may ship `bench` or `xtask`. Record new dependencies by crate and
  table in `ALLOWED` in `crates/xtask/tests/lint_policy.rs` and all external
  packages, including transitive ones, in `THIRD_PARTY`. Run
  `cargo test --locked -p xtask --test lint_policy`.
- Add a regression test for each new check and confirm the test fails
  with the check disabled. Update `crates/xtask/requirements.toml` when renaming a
  critical test. Follow [policy review](CONTRIBUTING.md#changing-a-policy-a-pin-or-a-threshold)
  for policies, pins and thresholds.

## Changes that travel together

- Update [docs](docs/README.md) with the code. Keep dependency lists complete
  wherever given. Link platform-specific mapping facts to `mapfile`'s source.
  Update the CLI, configuration or parser reference for changes to those contracts.
  Put plans on [the roadmap](https://github.com/maltemindedal/scribe/issues/1).
- Pair each project skill under `.agents/skills/` with its relative link in
  `.claude/skills/`.
- Use the PR template with `Closes #N` and a `## Merge method` section
  checked by `cargo xtask pr-check`. The `ready-for-agent` label marks a
  fully specified issue.
