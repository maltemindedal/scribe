# Build and test the workspace

A contributor builds every crate and runs the unit tests with the pinned toolchain, as the README quick start and CI do.

## Sub-features

- `all` runs workspace tests, CLI checks, the offline model fixture and the server stub.
- `pr` adds formatting, Clippy, warnings as errors, real CI model validation and the ignored model tests.
- `build` runs `cargo build --locked --workspace` and exits 0.
- `test` runs `cargo test --locked --workspace`, where every `test result:` line is `ok`.

## How to get to it (user POV)

- Run `cargo build --workspace` and `cargo test --workspace` at the repo root.

## Driving it with verify.sh

Preconditions:

- `verify.sh doctor` passes. Run `cargo fetch --locked` once before offline `all`. Expect only the server skip in `all`.

- **Build.** Run `verify.sh build`. The output shows `[build] exit=0`.
- **Test.** Run `verify.sh test`. The output shows `PASS all <N> test result lines are ok` and a count such as `N passed, 18 ignored`. A line `kernels: neon` or `kernels: avx2` names the SIMD kernels that were compared with the scalar ones. An x86-64 CPU without AVX2, FMA and F16C fails here.
- **Before a PR.** Run `verify.sh pr` with the four CI models in `models/` or an absolute `SCRIBE_MODELS` directory. Missing models fail after the lightweight checks. Run `verify.sh models` to fetch them, or use the shared cache described in `MODELS.md`. The PR mode always selects `ci`.
- **Proof.** Check `fmt.exit`, `clippy.exit`, `test.summary`, `models-warm.stdout`, and the [model test evidence](model-test.md). A successful run ends with `RESULT: PASS (pr)`.

## Gotchas

- `pr` and its two CI phases set `RUSTFLAGS=-D warnings` and the first phase runs `cargo fmt --all --check` and `cargo clippy --locked --workspace --all-targets -- -D warnings`. It covers the host platform. CI still checks both architectures and the separate PR metadata workflow checks the merge method.
- Exactly 18 tests are ignored on purpose. Twelve need the CI GGUF files under `models/` or `$SCRIBE_MODELS`. One needs llama.cpp reference dumps (see `features/llama-cpp-reference.md`), three need the files that `cargo xtask reference` writes (see [the guide](../../../../docs/guides/running-the-model-tests.md#3-compare-qwen3-with-hugging-face)), and two compare Q8_0 with llama.cpp on one platform (see [its README](../../../../tools/llama.cpp/README.md#q8_0-against-llamacpp)).
