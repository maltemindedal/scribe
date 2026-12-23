# AGENTS.md

Scribe is a from-scratch LLM inference engine in Rust, built in milestones from
the [roadmap issue #1](https://github.com/maltemindedal/scribe/issues/1).
[The architecture overview](docs/architecture/overview.md#crates) says what each
of its eleven crates does today. `engine` and `server` are stubs. A change has to
keep every check green on both x86-64 Linux and arm64 macOS, keep `unsafe` where
it is allowed, and leave the docs matching the code.

Scribe targets Unix only (Linux, macOS, and other Unix). Windows isn't
supported: `mapfile` doesn't build there, and `gguf` needs it.

`crates/kernels`, `crates/mapfile` and `crates/gguf` have an `AGENTS.md` with
the rules that apply only there.

## Commands

From the repository root, use the same verifier as CI. See
[CONTRIBUTING.md](CONTRIBUTING.md#verification-commands) for the individual checks.

```sh
verify=.agents/skills/verify-scribe/scripts/verify.sh
cargo fetch --locked
"$verify" all
"$verify" models  # when the four CI models need provisioning
"$verify" pr      # required before opening a PR
```

- `all` runs offline after provisioning. Expect the server skip for #36.
  It omits formatting, Clippy, warnings enforcement, real models, Python
  conformance and llama.cpp. Report every failure and skip.
- `pr` requires all four local CI models and fails on any skipped step.
  CI runs its two phases around the cache restore on both architectures.
  The PR body check runs separately.
- The [skill](.agents/skills/verify-scribe/SKILL.md) describes the other modes.
- [Crate boundaries](docs/architecture/overview.md#boundaries-enforced-in-code)
  and critical requirements only:
  `cargo test --locked -p xtask --test lint_policy`.
- Rust 1.99.1 is pinned in `rust-toolchain.toml`. Install it with
  `rustup toolchain install`.
- Single test: `cargo test --locked -p gguf --test strictness <name>`.
- Use one worktree per task, each with its own target directory and an absolute
  `SCRIBE_MODELS`, if you set one. See
  [working in parallel](CONTRIBUTING.md#working-in-parallel).
- Focused checks with real models:
  [model tests](docs/guides/running-the-model-tests.md).

## Conventions

- `unsafe` only in `kernels` and `mapfile`. The workspace lints forbid
  `unsafe_code`, and every other crate takes them with
  `[lints] workspace = true` and has `#![forbid(unsafe_code)]`. A new crate
  needs that `[lints]` table. Code that needs `unsafe` goes into one of those
  two crates behind a safe function, never behind `#[allow(unsafe_code)]`.
- Library code avoids the usual panic sites: the workspace denies
  `clippy::unwrap_used`, `clippy::expect_used`, `clippy::panic`,
  `clippy::todo`, `clippy::unimplemented` and `clippy::unreachable`, and
  `clippy.toml` bans a few calls (see
  [workspace settings](docs/reference/configuration.md#workspace-settings)).
  Tests may use the first three. An integration test file needs a crate-level
  `#![allow(..., reason = "...")]` for that. The other three and the banned
  calls apply to tests too. Any other exception is
  `#[expect(lint, reason = "...")]` on the smallest item. Indexing, `assert!`
  and arithmetic overflow are not denied.
- Load weights with `GgufFile::open`, which reads the file into owned memory
  up to a limit. Use `GgufFile::map` only where nothing can write or truncate
  the file, and outside tests say so at the call. Inspect a file with
  `GgufHeader`, which must not read the weights. Don't use `memmap2`'s
  `map_if_safe`
  ([ADR 0005](docs/architecture/decisions/0005-owned-weight-storage.md)).
- `gguf` depends on `kernels` and `mapfile`. `mapfile` depends on `memmap2`,
  and `memmap2` depends on `libc`. `mapfile` depends on no workspace crate.
  `model` depends on `gguf` and `kernels`. Its tests also use `bench`.
  `cli` depends on `bench`, `gguf`, `model` and `tokenizer`. `tokenizer` depends on `gguf`.
  Its tests also use `fancy-regex`, which adds `aho-corasick`, `bit-set`,
  `bit-vec`, `memchr`, `regex-automata` and `regex-syntax` to `Cargo.lock`.
  No other third-party dependencies. `engine` has no HTTP and no JSON.
  `server` is the only crate allowed `serde_json`. Apart from `cli`, no crate
  ships `bench` or `xtask`.
  To allow a new dependency, add it to `ALLOWED` in
  `crates/xtask/tests/lint_policy.rs`. When it comes from crates.io, add it to
  `THIRD_PARTY` there too, with every package it brings in. An entry covers one
  crate and one kind of table.
- Never commit model files (`/models/`, `*.gguf` are gitignored).
- Every check must be shown to be able to fail: add a test for it and confirm
  that the test goes red with the check disabled.
- `crates/xtask/requirements.toml` names the tests of critical rules. When you
  rename such a test, change its entry.
- Changing a policy, a pin or a threshold follows
  [its own review](CONTRIBUTING.md#changing-a-policy-a-pin-or-a-threshold).
- Pull requests use `.github/pull_request_template.md` and say `Closes #N`.
  `cargo xtask pr-check` enforces the `## Merge method` section in CI.

## Docs

The code is the source of truth: when docs and behaviour disagree, fix the
docs, in the same PR as the code. Document only what is built; link planned
work to the roadmap.

- Adding a `scribe` command or option: `docs/reference/cli.md`.
- Adding an environment variable or changing toolchain or workspace settings:
  `docs/reference/configuration.md`.
- Changing the `gguf` API, a validation rule or an `ErrorKind`:
  `docs/reference/gguf-parser.md`.
- Filling a stub crate or adding a dependency between crates:
  `docs/architecture/overview.md`.
- A decision with a written rationale gets a record in
  `docs/architecture/decisions/`, in the shape of the existing ones.
- Adding a doc: give it a row in `docs/README.md`.
- `cargo xtask docs-check` runs inside `cargo test --workspace`. It reads
  Markdown outside code fences and whole-line comments in `.rs` and `.sh`
  files. It skips `research/`, `target/`, `models/`, the llama.cpp checkout
  and build, and every hidden directory except `.agents/`. It checks only
  these statements, so a green run says nothing about any other:
  - Where the `mmap` flags apply is stated only by their one owner (`FACTS`
    in `crates/xtask/src/docs.rs`). Link to the owner instead.
  - "`A` depends on `B`", "`A` depends on no workspace crate" and "`B`, which
    `A` uses" match `[dependencies]` in `Cargo.toml`, or `Cargo.lock` for a
    third-party `A`. A name that is neither a workspace crate nor in
    `Cargo.lock` is skipped, and so are the decision records. This file and
    the architecture overview must also name every dependency of each crate
    whose dependencies they describe.
  - Three fixed phrases (in `check`, same file) that deny third-party
    dependencies, or call a list of them complete, must not leave one out.
    Other wordings, and extra names in the list, are not checked.
  - An ignored-test count equals the number of `#[ignore` attributes.

## Agent skills

Project skills live in `.agents/skills/`. Claude Code reads skills only from
`.claude/skills/`, so each skill there is a relative symlink to its directory
in `.agents/skills/` (`.claude/skills/verify-scribe` ->
`../../.agents/skills/verify-scribe`). A new skill needs both: its directory
in `.agents/skills/` and its link in `.claude/skills/`.

### Verification

`.agents/skills/verify-scribe/` drives the build, tests, CLI and model fetch and
saves evidence under `/tmp/scribe-verify/`. Run
`.agents/skills/verify-scribe/scripts/verify.sh all` before claiming a change
works.

### Issue tracker

Issues are tracked in GitHub Issues for `maltemindedal/scribe`. The roadmap,
#1, groups every issue by milestone and gives a suggested order.

### Labels

`ready-for-agent` marks a fully specified issue.
[CONTRIBUTING.md](CONTRIBUTING.md#issues-and-pull-requests) explains the other
labels. Milestones are GitHub milestones, not labels.
