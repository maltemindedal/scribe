---
name: verify-scribe
description: Drive Scribe (Rust GGUF inference engine) the way a contributor or API client does and capture proof. Covers the workspace build and tests, the `scribe` and `gguf-card` CLIs, local PR checks, `cargo xtask models fetch`, and the ignored real-model tests, including header-card goldens. `verify.sh conformance` compares those goldens to `tools/gguf_dump.py` when gguf 0.19.0 is installed, and is not part of `all`. The OpenAI-compatible HTTP server (#36) is a stub that reports SKIP until it lands. Use before claiming a Scribe change works.
---

# Verify Scribe

Scribe is a Cargo workspace (`crates/*`, Rust 1.99.1 pinned in `rust-toolchain.toml`). Run `all` for routine checks and `pr` for the local CI checks before a pull request. The HTTP server is a stub until #36 lands. The workspace excludes `research/` and `fuzz/`. The CLI test uses a committed fuzz seed without running the fuzzer.

Everything goes through one helper, run from anywhere in the checkout:

```sh
.agents/skills/verify-scribe/scripts/verify.sh <doctor|build|test|cli|model-fixture|models|model-test|conformance|server|reference|cleanup|pr|ci-checks|ci-models|oracle|all>
```

Each step prints `PASS`/`FAIL`/`SKIP` lines and ends with `RESULT: PASS`, `RESULT: PASS with SKIP` or `RESULT: FAIL`. A skip leaves that feature unverified. In `pr`, `ci-checks`, `ci-models` and `oracle`, any skipped step fails the run.

## Launch

Nothing stays running. Scribe is a short-lived CLI today, so launch means building once: `verify.sh build` runs `cargo build --locked --workspace` and is ready when it exits 0. The binary is `target/debug/scribe`. Each CLI drive is a fresh process, so there is no shared state to isolate. Teardown is `verify.sh cleanup`.

Models are the one piece of state. They live in `models/` (gitignored) or in `$SCRIBE_MODELS`. Point `SCRIBE_MODELS` at an absolute scratch directory when a run must not reuse or touch the shared cache.

## Doctor

`verify.sh doctor` is read-only. It prints the artifacts directory, the commit and branch, the architecture, rustc version and target, and the target directory Cargo uses. It passes the toolchain when rustc is exactly the `channel` in `rust-toolchain.toml` and prints `WARN` for any other version, which is neither a skip nor a failure. Report that warning with your results. It fails below the `rust-version` in `Cargo.toml`. It also fails when `curl` is missing or older than 8.4.0, which `models fetch` needs. It also counts the files in the models directory. Run it first, and again whenever a result looks wrong.

## Drive

- `verify.sh test` runs `cargo test --locked --workspace --no-fail-fast` and requires a zero exit and every `test result:` line to be `ok`. It also requires the test that shows that this CPU has SIMD kernels, NEON on arm64 or AVX2 with FMA and F16C on x86-64, and prints which. 18 tests are ignored by design: `parses_qwen3_0_6b_q8_0`, `tensor_bytes_over_every_qwen3_tensor_is_a_lookup`, `open_qwen3_does_not_resident_the_file`, `owned_qwen3_holds_one_copy_of_the_file`, `inspecting_qwen3_reads_only_the_header`, `card_matches_committed_goldens`, `seeded_header_mutations_do_not_panic`, `stories260k_every_header_prefix_is_an_error`, `info_matches_the_ci_models`, the two in `crates/model/tests/real_models.rs` (`stories260k_refuses_a_token_past_its_context` and `qwen3_has_the_same_bits_for_every_split`), `vocabularies_match_the_llama_cpp_goldens`, the five in `crates/cli/tests/qwen3.rs` (`dump_logits_runs_the_pinned_qwen3_q8_0_file`, `qwen3_agrees_with_transformers_at_every_layer`, `qwen3_continues_a_prompt_as_transformers_does`, `qwen3_q8_0_agrees_with_llama_cpp` and `qwen3_q8_0_continues_a_prompt_as_llama_cpp_does`), and the llama.cpp KLD test in `crates/bench/tests/kld.rs`. The `hf_reference` tests of `bench` need `python3`.
- `verify.sh cli` checks the real `scribe` process, including aliases, extra arguments, streams and exit codes. The `gguf_card_cli` integration test checks `gguf-card dump`, `header` and `accept` against small fixtures. The `info` tests run `scribe info` on a generated file and need `python3` to read its JSON.
- `verify.sh model-fixture` compiles the xtask source with two private three-byte model pins. A stand-in for curl supplies the bytes. Two directories reuse one read-only cache entry. The test rejects a corrupt local copy and a stale link, and repairs both without another download. It then drives an oversized response, a stalled transfer, a killed fetch and concurrent fetches. Each must publish nothing partial, leave the other cache entry alone and let the next fetch succeed.
- `verify.sh models` runs `cargo xtask models fetch --set ${SCRIBE_VERIFY_SET:-ci}` twice. The first run may download about 810 MB for CI. Both runs must match the manifest names and sizes on disk and in the transcript. The second must report every file already present.
- `verify.sh model-test` uses the CI workspace selection with `--show-output`, excluding the llama.cpp KLD test, the three that need the files of `cargo xtask reference` and the two that compare Q8_0 with llama.cpp on one platform, and running the seeded mutation test and the Qwen3 Q8_0 test separately with `--profile mutation`. It requires all twelve model tests by name, one RSS report per mode (`mapped`, `owned`, `inspection`) and a failed eager-read control of the mapping with the expected VmRSS diagnostic. It prints `UNAVAILABLE` for each check that the platform cannot make, which fails the run on Linux. See [model tests](features/model-test.md).
- `verify.sh conformance` runs `tools/gguf_dump.py --out` for each of the four CI models and `cmp`s the result to `crates/gguf/tests/golden/<stem>.json`. It is not part of `all`. It prints `SKIP` when `python3` cannot import `gguf` at version `0.19.0`. That `SKIP` does not verify the goldens. Run `models` first.
- `verify.sh reference` runs `tools/llama.cpp/run.sh`, which builds llama.cpp at `tools/llama.cpp/PIN` and dumps stories15M-q8_0 and Qwen3-0.6B-Q8_0. It checks that llama-perplexity's self KLD is within 1e-5 of 0 for both models (it is float noise around 0, measured 0.000001 ± 0.000001), and that each 17-token dump records `-nr`, `system_info`, the pinned commit and the cmake flags in `BUILD_INFO`. It then runs `cargo run -p bench --bin compare`. The logits compared with themselves must give `check mean_kld <= 0e0: PASS`, and with a 1e-3 perturbed copy they must give `FAIL` and exit 1. Last, it reruns the Qwen3 17-token dump and requires the same `SHA256SUMS`. It SKIPs without `git`, `cmake` and `c++`, or without both models. Run `models` first. The first run fetches and builds llama.cpp, which took 105 s in total on an 8-core box. Later runs take about 20 s.
- `verify.sh server` is a stub. It prints `SKIP` while `crates/server` is empty and `scribe` has no `serve` command. Once either exists, the stub turns into `FAIL` so the next agent replaces it with a real launch and drive (see `features/openai-server.md`).
- `verify.sh all` sets `CARGO_NET_OFFLINE=true` after you provision dependencies with `cargo fetch --locked`. It runs doctor, workspace tests, CLI checks, the isolated fetch fixture, the server stub and cleanup. Expect a server skip for #36. It omits formatting, Clippy, warnings enforcement, real model downloads, model tests, conformance and reference builds.
- `verify.sh pr` runs format, Clippy, workspace tests and CLI checks with `RUSTFLAGS="-D warnings"`, plus the isolated fetch fixture. It then requires all four local CI models, revalidates them with xtask and runs `model-test`. Missing files fail the run. Use `verify.sh models` explicitly to download them. See [build and test](features/build-and-test.md).
- CI splits `pr` into `ci-checks` and `ci-models` around the model cache restore. Only the latter may download missing models. Both platforms use the same required checks. PR metadata runs separately.
- Weekly `verify.sh oracle` regenerates the Qwen card and runs the pinned 17-token reference controls with generated inputs. It reuses a local Qwen file or downloads it into the private evidence directory. See [scheduled checks](../../../CONTRIBUTING.md#scheduled-checks).

Feature recipes are in [`features/README.md`](features/README.md).

## Evidence

Each invocation creates a private directory under `/tmp/scribe-verify/` with `mktemp -d` and uses `umask 077`. Set `SCRIBE_VERIFY_RUN=<id>` to reuse `/tmp/scribe-verify/<id>` across sequential steps. An explicit `SCRIBE_VERIFY_ARTIFACTS` directory takes precedence. Each drive writes `<name>.cmd`, `<name>.stdout`, `<name>.stderr` and `<name>.exit`. `rustc.stdout` and `target` record the toolchain for `doctor` and the required modes. `ignored` lists the deferred tests. `test.summary` collects the `test result:` lines.

Proof standards:

- Drive the real binary and the real `cargo xtask` entry point, never internal functions.
- Capture the command and its exit code, not just the output.
- For `models`, inspect `models.pins`, `models-ls.txt` and both fetch transcripts. The fixture keeps its private files under `fixture.*` in the evidence directory.
- A `SKIP` is never a pass for that feature. Report it as unverified.

## Cleanup

`verify.sh cleanup` reports the evidence directory. The verifier starts no services and leaves files and processes alone. Downloaded models are kept on purpose because they are a pinned, verified cache. Delete a scratch `SCRIBE_MODELS` directory yourself if you created one.

## Helpers

- `scripts/verify.sh` is the entry point. It sources `scripts/models.sh` for model checks. The fixture step runs `scripts/test-doctor.sh` to check the toolchain and curl comparisons, `scripts/test-evidence.sh` to exercise missing results, skips and incorrect negative controls, and `scripts/test-artifacts.sh` to check concurrent runs, directory overrides and cleanup.
