# Getting started

This tutorial takes you from a fresh machine to a built Scribe workspace with
passing tests and a running `scribe` binary. It assumes you have used a
terminal before but not necessarily Rust.

Scribe is early in development. Today the workspace builds, the GGUF parser
is tested, `scribe info` prints the header of a GGUF file, `scribe tokenize`
prints the token ids of a text, and `scribe dump-logits` runs a Llama or Qwen3
model on token ids, slowly.
It does not generate text yet; the [roadmap](https://github.com/maltemindedal/scribe/issues/1)
lists what comes next.

## 1. Install the prerequisites

You need:

- **Git**, to clone the repository.
- **rustup**, the Rust toolchain installer, from <https://rustup.rs>.
- **Python 3**, for the tests that read the JSON of `scribe info`, run the
  [reference tools](../tools/reference/README.md) with `bench`, and check the
  [tokenizer goldens](tokenizer.md). It needs no packages.

You do not need to install a specific Rust version yourself. The repository
pins Rust 1.99.1 with `rustfmt` and `clippy` in
[`rust-toolchain.toml`](../rust-toolchain.toml), and rustup installs it in the
next step.

## 2. Clone the repository

```sh
git clone https://github.com/maltemindedal/scribe
cd scribe
```

## 3. Install the pinned toolchain

```sh
rustup toolchain install
rustup show active-toolchain
```

`rustup toolchain install` with no arguments reads `rust-toolchain.toml`.
The second command confirms which toolchain is active. On Linux x86-64 it
prints:

```text
1.99.1-x86_64-unknown-linux-gnu (overridden by '/path/to/scribe/rust-toolchain.toml')
```

The target triple differs on other platforms (for example
`aarch64-apple-darwin` on Apple silicon).

## 4. Build the workspace

```sh
cargo build --workspace
```

This compiles all eleven crates under `crates/`. The first build downloads
`memmap2` and `libc`. `gguf` depends on `mapfile`, `mapfile` depends on
`memmap2`, and `memmap2` depends on `libc`.

## 5. Run the tests

```sh
cargo test --workspace
```

Every `test result:` line reports `ok`. Most crates have no tests yet; the
GGUF parser's tests do the work. 18 tests are reported as ignored. Cargo
may print them in a different order:

```text
test parses_qwen3_0_6b_q8_0 ... ignored, needs models/Qwen3-0.6B-Q8_0.gguf (see #5)
test tensor_bytes_over_every_qwen3_tensor_is_a_lookup ... ignored, needs models/Qwen3-0.6B-Q8_0.gguf (see #5)
test open_qwen3_does_not_resident_the_file ... ignored, needs models/Qwen3-0.6B-Q8_0.gguf (see #5)
test owned_qwen3_holds_one_copy_of_the_file ... ignored, needs models/Qwen3-0.6B-Q8_0.gguf (see #5)
test inspecting_qwen3_reads_only_the_header ... ignored, needs models/Qwen3-0.6B-Q8_0.gguf (see #5)
test card_matches_committed_goldens ... ignored, needs the CI models under models/ or $SCRIBE_MODELS
test seeded_header_mutations_do_not_panic ... ignored, needs the CI models under models/ or $SCRIBE_MODELS
test stories260k_every_header_prefix_is_an_error ... ignored, needs the CI models under models/ or $SCRIBE_MODELS
test info_matches_the_ci_models ... ignored, needs the CI models under models/ or $SCRIBE_MODELS
test stories260k_refuses_a_token_past_its_context ... ignored, needs models/stories260K.gguf
test qwen3_has_the_same_bits_for_every_split ... ignored, needs models/Qwen3-0.6B-Q8_0.gguf and models/Qwen3-0.6B-F32.gguf (cargo xtask reference), and --release
test dump_logits_runs_the_pinned_qwen3_q8_0_file ... ignored, needs models/Qwen3-0.6B-Q8_0.gguf, and an optimised build
test qwen3_agrees_with_transformers_at_every_layer ... ignored, needs models/Qwen3-0.6B-F32.gguf and its dumps (cargo xtask reference), and --release
test qwen3_continues_a_prompt_as_transformers_does ... ignored, needs models/Qwen3-0.6B-F32.gguf (cargo xtask reference), and --release
test qwen3_q8_0_agrees_with_llama_cpp ... ignored, needs models/Qwen3-0.6B-Q8_0.gguf and its llama.cpp dump (tools/llama.cpp/README.md), and --release
test qwen3_q8_0_continues_a_prompt_as_llama_cpp_does ... ignored, needs models/Qwen3-0.6B-Q8_0.gguf, and --release. Per platform: made on arm64 macOS
test vocabularies_match_the_llama_cpp_goldens ... ignored, needs the CI models under models/ or $SCRIBE_MODELS
test llama_cpp_logits_have_zero_kld_with_themselves_and_not_with_a_perturbed_copy ... ignored, needs models/reference/llama.cpp dumps (tools/llama.cpp/run.sh)
```

They need real model files. [Running the model tests](guides/running-the-model-tests.md)
shows how to run them.

## 6. Run the `scribe` binary

```sh
cargo run -p cli -- --help
```

Expected output:

```text
scribe: a from-scratch LLM inference engine

Usage: scribe <COMMAND>

Commands:
  dump-logits <MODEL> --ids <IDS> [--all-positions] [--dump-dir <DIR>]
                 Run a llama or qwen3 model on token ids, print its top
                 tokens, and write logits and activations for `compare`
  info [--json] <FILE>
                 Print the metadata and tensor table of a GGUF file
  tokenize <MODEL> [--ids|--pieces] [--add-special] [--parse-special]
           [--] [TEXT]
                 Print the token ids of a text, or of stdin

Other commands are planned; see the roadmap at
https://github.com/maltemindedal/scribe/issues/1

Options:
  -h, --help     Print help
  -V, --version  Print version
```

The package is called `cli`; the binary it builds is called `scribe`. The
[CLI reference](reference/cli.md) lists every option and command.

## Next steps

- To change code, read [CONTRIBUTING.md](../CONTRIBUTING.md).
- To understand how the crates fit together, read the
  [architecture overview](architecture/overview.md).
