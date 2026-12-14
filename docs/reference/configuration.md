# Configuration reference

Scribe has no runtime configuration yet: the `scribe` binary reads no
environment variables or config files. This page lists the settings that
affect building and testing.

## Environment variables

| Variable | Used by | Type | Default | Effect |
|---|---|---|---|---|
| `AGENT_TEST_WORKERS` | [`tools/test-lean.sh`](../../tools/test-lean.sh) | Positive decimal integer | Unset | Suggests a job count for Cargo and a thread count for each test binary. |
| `SCRIBE_MODELS` | Model tests ([`crates/gguf/tests/qwen3.rs`](../../crates/gguf/tests/qwen3.rs), [`crates/gguf/tests/resident.rs`](../../crates/gguf/tests/resident.rs), [`crates/gguf/tests/conformance.rs`](../../crates/gguf/tests/conformance.rs)), `cargo xtask models fetch`, `fuzz/run.sh` | Directory path | `models/` at the repository root | Directory the ignored model tests load model files from, `cargo xtask models fetch` downloads them into, and `fuzz/run.sh` reads CI headers from. |
| `SCRIBE_EAGER_READ` | [`crates/gguf/tests/resident.rs`](../../crates/gguf/tests/resident.rs) | Present or absent | Absent | When set to any value, the resident-set test opens the model with `MapOptions { populate: true }`. That prefaults the file inside `open` and the test fails; where it applies is in [`Mapped::open`](../../crates/mapfile/src/lib.rs). `verify.sh model-test` runs the test once with the variable unset, then sets it for one extra run that must fail. |

### `AGENT_TEST_WORKERS`

For [one-off local tests](../../CONTRIBUTING.md#one-off-local-tests), the
script uses this hint as the default for `CARGO_BUILD_JOBS` and
`RUST_TEST_THREADS` independently. Existing values win, as do Cargo's
`-j` and the test harness's `--test-threads` after `--`. To avoid raising
a configured limit, the script scans Cargo config files in the current
directory, its ancestors and Cargo home. A mention of `jobs` or
`RUST_TEST_THREADS` leaves that setting alone. A mention of `include`
or explicit `--config` disables both hints. The script ignores missing
or invalid hints and counts above the available CPUs (`nproc`, falling
back to `getconf _NPROCESSORS_ONLN`). Ordinary Cargo commands ignore the hint.

The runner appends the warning policy to `RUSTFLAGS` (or
`CARGO_ENCODED_RUSTFLAGS` when set). Pass custom compiler flags there,
since Cargo gives these variables precedence over config file flags.

### `SCRIBE_MODELS`

When set, model files are looked up as `$SCRIBE_MODELS/<file>`. When unset,
they are looked up in `crates/gguf/../../models/`, which is `models/` at the
repository root. A relative value is resolved against the test's working
directory, which Cargo sets to the crate directory (`crates/gguf/`), so use
an absolute path.

The llama.cpp reference tools also write dumps under
`$SCRIBE_MODELS/reference/`. Keep this path separate per worktree. To share
only verified model files, use
[`cargo xtask models fetch --cache-dir DIR`](../../MODELS.md#reuse-downloads-across-worktrees).

### `SCRIBE_EAGER_READ`

Used only by `open_qwen3_does_not_resident_the_file`. Any value, including an
empty one, makes that test call `GgufFile::open_with` with `populate: true`.
`MAP_POPULATE` prefaults the file during `open` and the resident-set
assertion fails. Where the flag does nothing (see
[`Mapped::open`](../../crates/mapfile/src/lib.rs)), the test reads the mapping
`open` returned instead, which fails the same assertion. Leave
the variable unset to run the test for real. `verify.sh model-test` sets it
for one extra run and requires that run to fail.

### CI-only variables

The CI workflow ([`.github/workflows/ci.yml`](../../.github/workflows/ci.yml))
sets these for every job. Set them locally to reproduce CI exactly.

| Variable | CI value | Effect |
|---|---|---|
| `RUSTFLAGS` | `-D warnings` | Compiler warnings fail the build. |
| `CARGO_TERM_COLOR` | `always` | Coloured Cargo output in logs. |

## Toolchain

[`rust-toolchain.toml`](../../rust-toolchain.toml) pins the channel and
components rustup installs:

| Key | Value |
|---|---|
| `channel` | `1.99` |
| `components` | `rustfmt`, `clippy` |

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
| `exclude` | `research`, `fuzz` (`research/` holds imported artifacts, `fuzz/` is the cargo-fuzz harness; CI builds neither) |
| Lint `unsafe_code` | `forbid`. `kernels` and `mapfile` are the exceptions: they don't inherit the workspace lints and repeat every other lint in their own `[lints]` tables. `crates/xtask/tests/lint_policy.rs` checks each member's manifest. |
| Lint `unsafe_op_in_unsafe_fn` | `deny` |
| Lint group `clippy::all` | `warn` |
| Lints `clippy::unwrap_used`, `clippy::expect_used`, `clippy::panic`, `clippy::todo`, `clippy::unimplemented` | `deny`. [`clippy.toml`](../../clippy.toml) sets `allow-unwrap-in-tests`, `allow-expect-in-tests` and `allow-panic-in-tests` to `true`, which covers `#[cfg(test)]` code. An integration test under `crates/*/tests/` opts in with a crate-level `#![allow(..., reason = "...")]`. Any other exception is an `#[expect(lint, reason = "...")]` on the smallest item. |
| `disallowed-methods` in `clippy.toml` | `Vec::with_capacity`, `HashSet::with_capacity` and `HashMap::with_capacity` (a count from a file must not size an allocation; `gguf` has `capped_vec` and `capped_set`), `f64::max`, `f64::min`, `f32::max` and `f32::min` (they drop NaN; use `bench::nan_max` for `f64`, and write the same for `f32`), `str::replace` (it silently does nothing when the pattern is absent; use `split_once`), and `core::mem::transmute`. Each entry's `reason` names the replacement. |
| `[profile.release]` `lto` | `"fat"` |
| `[profile.release]` `codegen-units` | `1` |
| `[profile.lean]` | inherits `test`, with `debug = 0` and `incremental = false` for disposable builds. |
| `[profile.mutation]` | inherits `release`, with `overflow-checks = true` and `debug-assertions = true`. CI and `verify.sh model-test` build `seeded_header_mutations_do_not_panic` with `--profile mutation`. |
| `[profile.dev.package.xtask]` `opt-level` | `3` (the xtask hashes multi-gigabyte files) |

[`.cargo/config.toml`](../../.cargo/config.toml) defines the alias
`cargo xtask` = `cargo run --package xtask --`.
