# Scribe documentation

Scribe is in early development: the workspace, CI, the GGUF parser, `scribe info`, a
forward pass in `f32` and Q8_0 for Llama and Qwen3, with NEON or AVX2 for the `f32`
operations, a byte-level BPE tokenizer and a token sampler (not used by any command yet) exist,
and the rest is planned on the [roadmap](https://github.com/maltemindedal/scribe/issues/1).
These docs cover what is built, and decisions that are marked as not built.

## Tutorial

| Document | Covers | For |
|---|---|---|
| [Getting started](getting-started.md) | From a fresh machine to a built workspace, passing tests and a running `scribe` binary. | Newcomers |

## How-to guides

| Document | Covers | For |
|---|---|---|
| [llama.cpp reference dumps](../tools/llama.cpp/README.md) | Building llama.cpp at the pinned commit, dumping activations and logits, and comparing them by NMSE and KL divergence. | Contributors |
| [Hugging Face reference dumps](../tools/reference/README.md) | Writing the float32 activations of Qwen3-0.6B and an F32 GGUF with the same weights, how they compare with llama.cpp, and how Scribe is accepted against them, over every layer and 64 greedy tokens. | Contributors |
| [Generated test model](../tools/tiny-model/README.md) | Writing the small F32 model that checks the forward pass, and regenerating its llama.cpp reference. | Contributors |
| [Dequantiser fixtures](../crates/kernels/tests/golden/README.md) | Regenerating the gguf-py results that check the scalar dequantisers, and where the samples come from. | Contributors |
| [Running the model tests](guides/running-the-model-tests.md) | Downloading the pinned test models with `cargo xtask models fetch` and running the ignored tests against them. | Contributors |

## Reference

| Document | Covers | For |
|---|---|---|
| [CLI](reference/cli.md) | Options, commands, output and exit codes of the `scribe` binary. | Users |
| [Configuration](reference/configuration.md) | Environment variables, the pinned toolchain and workspace settings. | Contributors |
| [GGUF parser](reference/gguf-parser.md) | The `gguf` crate's API, validation rules and error kinds. | Contributors and library users |
| [Tokenizer](tokenizer.md) | How a vocabulary is loaded, how text becomes ids and ids become bytes, where that differs from llama.cpp, the texts and token ids that the tokenizer has to match, how to regenerate them, and why Scribe follows llama.cpp and not Hugging Face. | Contributors |
| [Numerics](numerics.md) | The precision of each operation, the SIMD kernels and how they are picked, the accuracy of `expf`, and what the operations and the 16-bit float conversions do with infinity and NaN. Also the rules for Q8_0 products. | Contributors |

## Explanation

| Document | Covers | For |
|---|---|---|
| [Architecture overview](architecture/overview.md) | The eleven crates, the boundaries enforced in code, and how the GGUF parser and the forward pass work. | Contributors |
| [ADR 0001: Rust 1.99 as the minimum toolchain](architecture/decisions/0001-rust-1-99-toolchain-floor.md) | Why the workspace requires Rust 1.99. | Contributors |
| [ADR 0002: CI checks correctness only](architecture/decisions/0002-correctness-only-ci.md) | Why CI never measures performance and what runs where. | Contributors |
| [ADR 0003: Map GGUF files with memmap2, and keep blocks align-1](architecture/decisions/0003-mmap-and-align-1-blocks.md) | Why `gguf` maps with `memmap2`, why block structs live in `kernels`, and why Q8_K stays alignment 1. | Contributors |
| [ADR 0004: Confine mmap to mapfile, and make open a safe function](architecture/decisions/0004-mapfile-and-safe-open.md) | Why the `mmap` call lives in its own crate, why the workspace forbids `unsafe`, and why `GgufFile::open` is no longer `unsafe`. | Contributors |
| [ADR 0005: Load weights into owned memory, with the mapping as an option](architecture/decisions/0005-owned-weight-storage.md) | Why loading weights reads the file into an owned buffer by default, why `map_if_safe` is not used, and measured read times. | Contributors |
| [ADR 0006: Fix the summation order of Q8_0 products](architecture/decisions/0006-q8-0-summation-order.md) | Why every Q8_0 kernel adds its blocks in one order (built for the scalar kernels), what that costs on NEON, and how the rules are tested. | Contributors |
| [ADR 0007: Read a header without mapping it, within limits](architecture/decisions/0007-bounded-header-inspection.md) | Why a parsed file keeps its bytes, why a header is read and not mapped, and why the limits are not validation rules. | Contributors |

## Models

| Document | Covers | For |
|---|---|---|
| [`MODELS.md`](../MODELS.md) | The pinned test models: licence, role, size, what each exercises, and how to bump a pin. | Contributors |

## Research

| Document | Covers | For |
|---|---|---|
| [`research/README.md`](../research/README.md) | The imported research artifacts (report, `gguf_check.rs`, the `qk` kernels crate), their known caveats, and the tokenizer oracle in `tools/`. Not part of the build. | Contributors |

## Contributing

These live at the repository root, where GitHub looks for them.

| Document | Covers | For |
|---|---|---|
| [`CONTRIBUTING.md`](../CONTRIBUTING.md) | Development setup, the checks CI runs, working in parallel, changing policies, pins and thresholds, test layout, conventions, issue labels and pull requests. | Contributors |
| [`CODE_OF_CONDUCT.md`](../CODE_OF_CONDUCT.md) | Expected behaviour in the project and how to report a violation. | Everyone |
| [`SECURITY.md`](../SECURITY.md) | How to report a vulnerability privately, and what is in scope. | Security researchers |
| [`AGENTS.md`](../AGENTS.md) | Commands, conventions and doc rules for LLM coding agents working in this repo. | Coding agents |
| `AGENTS.md` of [`kernels`](../crates/kernels/AGENTS.md), [`mapfile`](../crates/mapfile/AGENTS.md) and [`gguf`](../crates/gguf/AGENTS.md) | The rules that apply only in that crate. | Coding agents and contributors |
