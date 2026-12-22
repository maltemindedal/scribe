# Scribe verification map

This directory is the maintained source for verifying the user-facing behavior of Scribe. Read this index before driving anything, then use the matching feature file as the recipe.

## Baseline preconditions

- A Scribe checkout whose toolchain resolves to Rust 1.99 (`rustup toolchain install` reads `rust-toolchain.toml`).
- `verify.sh doctor` exits 0.
- `verify.sh doctor`, and every mode that runs it, needs `curl` 8.4.0 or newer. Only downloading missing models needs access to huggingface.co. The CLI and fetch fixtures use local inputs.

## Driving conventions

- Run every step through `.agents/skills/verify-scribe/scripts/verify.sh`.
- Concurrent runs get separate private directories by default. To group sequential steps, reuse a `SCRIBE_VERIFY_RUN` id or set `SCRIBE_VERIFY_ARTIFACTS` to a private directory.
- Treat commands and expected strings as literal.

## Proof and skip reporting

- CLI proof is the command, stdout, stderr and exit code. `verify.sh` saves all four.
- Report a `SKIP` as unverified, with its reason. Never count it as covered by another path.

## Feature entry contract

Each feature file has an H1 title and a one-paragraph description, then exactly four H2 sections: `Sub-features`, `How to get to it (user POV)`, `Driving it with verify.sh`, `Gotchas`.

## Features

- [Build and test the workspace](./build-and-test.md) covers `all`, the local `pr` checks, `cargo build` and `cargo test --workspace`.
- [Command-line tools](./cli.md) covers `scribe` output and the `gguf-card` fixture.
- [Fetch test models](./models-fetch.md) covers the offline `model-fixture` recovery test and real `models` downloads and reuse.
- [Real-model parser test](./model-test.md) covers the ignored Qwen3 parser tests, the resident-set checks on `GgufFile::map`, `GgufFile::open` and `GgufHeader`, the ignored header-card tests, and the ignored tokenizer test.
- [Header-card conformance](./conformance.md) covers `verify.sh conformance`, which compares `tools/gguf_dump.py` to the committed goldens. It is not part of `all`.
- [llama.cpp reference dumps](./llama-cpp-reference.md) covers `tools/llama.cpp/run.sh` and the `bench` KLD/NMSE comparator.
- [OpenAI-compatible server](./openai-server.md) is a stub until #36 lands.
