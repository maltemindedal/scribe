# Configuration reference

The `scribe` binary reads one environment variable, `SCRIBE_FORCE_SCALAR`, and no
config files. The other settings on this page affect building and testing.

## Environment variables

| Variable | Used by | Type | Default | Effect |
|---|---|---|---|---|
| `SCRIBE_FORCE_SCALAR` | [`Kernels::active`](../../crates/kernels/src/dispatch.rs), so `scribe dump-logits` and the tests that run a model | Empty, `0` or any other value | Absent | Turns the SIMD kernels off. See [below](#scribe_force_scalar). |
| `SCRIBE_MODELS` | Model tests ([`crates/gguf/tests/qwen3.rs`](../../crates/gguf/tests/qwen3.rs), the three `crates/gguf/tests/resident*.rs`, [`crates/gguf/tests/conformance.rs`](../../crates/gguf/tests/conformance.rs), [`crates/cli/tests/info.rs`](../../crates/cli/tests/info.rs), [`crates/cli/tests/qwen3.rs`](../../crates/cli/tests/qwen3.rs), [`crates/model/tests/real_models.rs`](../../crates/model/tests/real_models.rs), [`crates/tokenizer/tests/goldens.rs`](../../crates/tokenizer/tests/goldens.rs)), `cargo xtask models fetch`, `cargo xtask reference`, `fuzz/run.sh` | Directory path | `models/` at the repository root | Directory the ignored model tests load model files from, `cargo xtask models fetch` downloads them into, and `fuzz/run.sh` reads CI headers from. |
| `SCRIBE_EAGER_READ` | [`crates/gguf/tests/resident.rs`](../../crates/gguf/tests/resident.rs) | Present or absent | Absent | When set to any value, the resident-set test of the mapping maps the model with `MapOptions { populate: true }`. That prefaults the file inside `map_with` and the test fails; where it applies is in [`Mapped::open`](../../crates/mapfile/src/lib.rs). `verify.sh model-test` runs the test once with the variable unset, then sets it for one extra run that must fail. |
| `CARGO_MANIFEST_DIR` | `cargo xtask` and the tests that read repository files or `models/` | Directory path | The path compiled into the program | Cargo sets it. The repository root is two levels above it. See [Target directory](#target-directory). |
| `CARGO` | [`crates/xtask/tests/lint_policy.rs`](../../crates/xtask/tests/lint_policy.rs) | Program path | `cargo` on the path | Cargo sets it. The test starts the same Cargo to read the dependency graph and to run the tests in `requirements.toml`. |
| `SCRIBE_DEQUANT_GOLDENS` | [`crates/kernels/tests/golden.rs`](../../crates/kernels/tests/golden.rs) | Directory path | `crates/kernels/tests/golden/` | Directory of [dequantiser fixtures](../../crates/kernels/tests/golden/README.md) to test instead of the committed ones. Use an absolute path. |
| `SCRIBE_HF_REFERENCE` | [`crates/bench/tests/hf_reference.rs`](../../crates/bench/tests/hf_reference.rs) | Directory path | A small dump that the test writes | Directory of [Hugging Face dumps](../../tools/reference/README.md#accepting) to run the acceptance controls on. Use an absolute path. |

### `SCRIBE_FORCE_SCALAR`

| Value | Kernels |
|---|---|
| Absent, empty or `0` | The best the CPU can run ([list](../numerics.md#simd-kernels)) |
| Anything else, such as `1` or `true` | Scalar |

A process reads the variable once, when it first needs the kernels. Changing it
later has no effect. Both settings give the same results. The variable is there to
rule the SIMD kernels out when you look for a bug, and for the
[acceptance profiles](../../tools/llama.cpp/README.md#accepting), which accept
only a scalar dump. The `mode` in `BUILD_INFO` says which kernels a dump used.

### `SCRIBE_MODELS`

When set, model files are looked up as `$SCRIBE_MODELS/<file>`. When unset,
they are looked up in `crates/gguf/../../models/`, which is `models/` at the
repository root. A relative value is resolved against the test's working
directory, which Cargo sets to the crate directory (`crates/gguf/`), so use
an absolute path.

The llama.cpp and Hugging Face reference tools also write dumps under
`$SCRIBE_MODELS/reference/`. Keep this path separate per worktree. To share
only verified model files, use
[`cargo xtask models fetch --cache-dir DIR`](../../MODELS.md#reuse-downloads-across-worktrees).

### `SCRIBE_EAGER_READ`

Used only by `open_qwen3_does_not_resident_the_file`. Any value, including an
empty one, makes that test call `GgufFile::map_with` with `populate: true`.
`MAP_POPULATE` prefaults the file during `map_with` and the resident-set
assertion fails. Where the flag does nothing (see
[`Mapped::open`](../../crates/mapfile/src/lib.rs)), the test reads the mapping
`map_with` returned instead, which fails the same assertion. Leave
the variable unset to run the test for real. `verify.sh model-test` sets it
for one extra run and requires that run to fail.

### Target directory

Use one Cargo target directory per worktree. Worktrees that share one, for
example through a global `CARGO_TARGET_DIR`, also share compiled programs.
Cargo compares modification times, so it can run a program built from the
other worktree's source.

`cargo xtask` and the tests read `CARGO_MANIFEST_DIR` when they run, so a
shared program still checks the documents, `Cargo.toml` files and models of
the worktree you run it from. Files embedded in the program, such as
`models.toml`, stay those of the worktree that built it.

`cargo run` and `cargo test` always set the variable, also when another Cargo
process started them. It is missing or names another package only when you
start a compiled program directly. `xtask` then uses the root it was compiled
in, unless the variable leads to a Scribe checkout. A test uses the variable
whenever it is set.

`verify.sh doctor` prints the target directory in use.

### Verification

[verify-scribe](../../.agents/skills/verify-scribe/SKILL.md) sets
`RUSTFLAGS=-D warnings` in `pr`, both CI phases and `oracle`. It clears
`CARGO_ENCODED_RUSTFLAGS` in these modes. `all` sets `CARGO_NET_OFFLINE=true`.
Run `cargo fetch --locked` once first. The verifier normalizes a relative
`SCRIBE_MODELS` against the workspace root.

## Toolchain

[`rust-toolchain.toml`](../../rust-toolchain.toml) pins the channel and
components rustup installs:

| Key | Value |
|---|---|
| `channel` | `1.99.1` |
| `components` | `rustfmt`, `clippy` |

`verify.sh doctor` compares `rustc` with `channel`. It warns about any other
version and fails below `rust-version`. The weekly job on current stable
relies on the warning not being a failure.

## Workspace settings

Set in the root [`Cargo.toml`](../../Cargo.toml) and inherited by every crate.

| Setting | Value |
|---|---|
| `edition` | `2024` |
| `resolver` | `3` |
| `rust-version` | `1.99` |
| `license` | `MIT` |
| `publish` | `false` |
| `members` | `crates/*` |
| `exclude` | `research`, `fuzz` (`research/` holds imported artifacts, `fuzz/` is the cargo-fuzz harness; only the scheduled workflow builds the harness) |
| Lint `unsafe_code` | `forbid`. `kernels` and `mapfile` are the exceptions: they don't inherit the workspace lints and repeat every other lint in their own `[lints]` tables. [`crates/xtask/tests/lint_policy.rs`](../../crates/xtask/tests/lint_policy.rs) checks each member's manifest, and the [dependency lists](../architecture/overview.md#boundaries-enforced-in-code). |
| Lint `unsafe_op_in_unsafe_fn` | `deny` |
| Lint group `clippy::all` | `warn` |
| Lints `clippy::unwrap_used`, `clippy::expect_used`, `clippy::panic`, `clippy::todo`, `clippy::unimplemented`, `clippy::unreachable` | `deny`. [`clippy.toml`](../../clippy.toml) sets `allow-unwrap-in-tests`, `allow-expect-in-tests` and `allow-panic-in-tests` to `true`, which covers `#[cfg(test)]` code for the first three lints. The other three apply there too. An integration test under `crates/*/tests/` opts in with a crate-level `#![allow(..., reason = "...")]`. Any other exception is an `#[expect(lint, reason = "...")]` on the smallest item. |
| `disallowed-methods` in `clippy.toml` | `Vec::with_capacity`, `Vec::reserve`, `Vec::reserve_exact`, `alloc::vec::from_elem` (what `vec![x; n]` calls), `String::with_capacity`, `HashSet::with_capacity` and `HashMap::with_capacity` (a count from a file must not size an allocation; `gguf` has `capped_vec` and `capped_set`), `f64::max`, `f64::min`, `f32::max` and `f32::min` (they drop NaN; use `bench::nan_max` for `f64`, and write the same for `f32`), `str::replace` (it silently does nothing when the pattern is absent; use `split_once`), and `core::mem::transmute`. Each entry's `reason` names the replacement. |
| `[profile.release]` `lto` | `"fat"` |
| `[profile.release]` `codegen-units` | `1` |
| `[profile.mutation]` | inherits `release`, with `overflow-checks = true` and `debug-assertions = true`. CI and `verify.sh model-test` build `seeded_header_mutations_do_not_panic` and `dump_logits_runs_the_pinned_qwen3_q8_0_file` with `--profile mutation`. |
| `[profile.dev.package.xtask]` `opt-level` | `3` (the xtask hashes multi-gigabyte files) |

Clippy does not fail on a path in `disallowed-methods` that does not exist, even
with `-D warnings`. It prints a warning at most, and nothing for a method of a
primitive type such as `f32::max`. `rejected_by_clippy` in
`crates/xtask/tests/lint_policy.rs` uses `vec![x; n]`, `Vec::reserve`,
`Vec::reserve_exact` and `String::with_capacity` under `#[expect]`, so Clippy
with `--all-targets -- -D warnings` fails when one of those four bans is missing
or misspelled.

`disallowed-methods` also has no setting for tests. In a test, put the
`#[expect]` on the function or statement: an `allow` for the whole file would
also turn off the bans on `str::replace` and `f32::max`.

`clippy::indexing_slicing` is off. With Clippy 0.1.100 and outside tests, it
fires in 106 places: 15 in `kernels`, 18 in `xtask`, 11 in `gguf`, 36 in `model`,
5 in `bench`, 7 in `cli` and 14 in `tokenizer`. The 14 in `sha256.rs` count once, although `bench` compiles
that file too. The parser and its types have 6 of the 11 in `gguf`, and `card.rs` has the other
5. Each of the 6 is in bounds because of a check that has already run, because
of its type or because the parser made the index itself, so the lint would add
exceptions and find no bug. The strictness, truncation and mutation tests cover
the parser instead.

[`.cargo/config.toml`](../../.cargo/config.toml) defines the alias
`cargo xtask` = `cargo run --package xtask --`.
