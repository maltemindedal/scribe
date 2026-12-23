# Running the model tests

Some tests check Scribe against real model files. They are marked
`#[ignore]`, so `cargo test --workspace` skips them. This guide shows how to
fetch the models they need and run them.

Today there are 18 such tests:

- `parses_qwen3_0_6b_q8_0` in
  [`crates/gguf/tests/qwen3.rs`](../../crates/gguf/tests/qwen3.rs) parses
  Qwen3-0.6B-Q8_0 and checks its tensor count, metadata count, vocabulary
  size and a set of tensor shapes.
- `tensor_bytes_over_every_qwen3_tensor_is_a_lookup` in the same file opens
  the model, once in owned memory and once mapped, and checks that a byte
  lookup of every tensor matches the lengths in the tensor table.
- `open_qwen3_does_not_resident_the_file` in
  [`crates/gguf/tests/resident.rs`](../../crates/gguf/tests/resident.rs) maps
  the same file and checks that the process resident set stays far below the
  file size until a tensor is touched. It also checks that `output.weight`
  is absent and that `output_weight` returns the `token_embd.weight` bytes.
- `owned_qwen3_holds_one_copy_of_the_file` in
  [`crates/gguf/tests/resident_owned.rs`](../../crates/gguf/tests/resident_owned.rs)
  reads the same file with `GgufFile::open`. It checks that the resident set
  grows by the file, and by no second copy.
- `inspecting_qwen3_reads_only_the_header` in
  [`crates/gguf/tests/resident_header.rs`](../../crates/gguf/tests/resident_header.rs)
  opens the same file with `GgufHeader`, and checks that the resident set grows
  by little more than the header.
- `card_matches_committed_goldens` in
  [`crates/gguf/tests/conformance.rs`](../../crates/gguf/tests/conformance.rs)
  compares `card::to_json` with the four files in
  `crates/gguf/tests/golden/`. It parses each model from a slice, in owned
  memory, mapped, and with `GgufHeader`, which must stop at the end of the
  tensor infos.
- `seeded_header_mutations_do_not_panic` in the same file copies each CI
  model's header and runs 3000 seeded mutations. About half of the flipped
  bytes land in the tensor-info span, from the first tensor info through
  `tensor_data_offset`. The rest stay inside the first 4096 bytes. It checks
  that `Gguf::parse` returns. It does not check how many of those buffers parse.
  To focus on this test, run
  `cargo test -p gguf --test conformance --profile mutation -- --ignored --exact seeded_header_mutations_do_not_panic`.
  CI and `verify.sh model-test` add `--locked` and `--show-output`.
  `[profile.mutation]` inherits release and turns overflow checks and debug
  assertions back on. `dump_logits_runs_the_pinned_qwen3_q8_0_file` uses it
  too. The other ignored tests that CI runs stay on the debug profile.
  On the macOS runner, a debug run of the conformance test binary took 45 to
  47 seconds.
- `stories260k_every_header_prefix_is_an_error` in the same file checks that
  `stories260K.gguf` parses, and that every prefix of its header, including
  the header itself, does not. The test fails before that loop when the
  header is longer than 64 KiB.
- `info_matches_the_ci_models` in
  [`crates/cli/tests/info.rs`](../../crates/cli/tests/info.rs) runs
  `scribe info` on the four CI models. It compares the JSON with the header
  cards, checks the tensor count of every type, and compares the text for
  `stories260K.gguf` with `crates/cli/tests/golden/stories260K.txt`. It needs
  `python3`.
- `dump_logits_runs_the_pinned_qwen3_q8_0_file` in
  [`crates/cli/tests/qwen3.rs`](../../crates/cli/tests/qwen3.rs) runs
  `scribe dump-logits` on Qwen3-0.6B-Q8_0 at 17 positions. It checks the top
  token of every position against llama.cpp on the same file, the name and shape
  of all 479 tensors, and that an id outside the vocabulary is refused before
  anything is written. At position 9 llama.cpp's top two tokens are nearly tied,
  and either passes. It runs the file with the scalar kernels and again with the
  SIMD ones, and every tensor must have the same bytes. It needs about 1.3 GB of memory, and an optimised build,
  because a debug build takes minutes to hash the model.
- `qwen3_agrees_with_transformers_at_every_layer` in the same file runs the F32
  file of Qwen3-0.6B at 1, 17, 128 and 1,000 positions and accepts the result
  against Hugging Face with the profile `qwen3-0.6b-f32`.
- `qwen3_continues_a_prompt_as_transformers_does` in the same file compares 64
  greedy tokens with the committed ones of Hugging Face. These two need files
  that [`cargo xtask reference`](../../tools/reference/README.md) writes, so CI
  skips both. [Section 3](#3-compare-qwen3-with-hugging-face) runs them.
- `qwen3_q8_0_agrees_with_llama_cpp` in the same file accepts 256 positions of
  Qwen3-0.6B-Q8_0 against llama.cpp on the same GGUF file.
- `qwen3_q8_0_continues_a_prompt_as_llama_cpp_does` in the same file compares 32
  greedy tokens with the committed ones of llama.cpp. Both hold for one
  platform, so CI skips them. The
  [llama.cpp README](../../tools/llama.cpp/README.md#q8_0-against-llamacpp) shows how
  to run them, and what to do on another platform.
- `stories260k_refuses_a_token_past_its_context` in
  [`crates/model/tests/real_models.rs`](../../crates/model/tests/real_models.rs)
  fills the 128 positions that `stories260K.gguf` allows. It checks that a longer
  prompt and one more token are refused with the numbers in the error, and that
  the session can go on after a truncation.
- `qwen3_has_the_same_bits_for_every_split` in the same file runs 520
  positions of Qwen3-0.6B, in Q8_0 and in F32, in one chunk, token by token, and
  in chunks of 7, 64 and 512, with the SIMD kernels and with the scalar ones.
  Every logit has to have the same bits. It needs the F32 file that `cargo xtask reference` writes, so CI skips it.
  [Section 4](#4-compare-the-ways-to-split-a-prompt) runs it.
- `vocabularies_match_the_llama_cpp_goldens` in
  [`crates/tokenizer/tests/goldens.rs`](../../crates/tokenizer/tests/goldens.rs)
  encodes every text and code point of the
  [tokenizer goldens](../tokenizer.md#checking) with the vocabularies of
  Qwen3-0.6B and SmolLM2-135M, compares the ids, and decodes them again.
- `llama_cpp_logits_have_zero_kld_with_themselves_and_not_with_a_perturbed_copy`
  in [`crates/bench/tests/kld.rs`](../../crates/bench/tests/kld.rs) needs the
  llama.cpp reference dumps for stories15M-q8_0 and Qwen3-0.6B-Q8_0. Write
  them first with `tools/llama.cpp/run.sh` (see
  [its README](../../tools/llama.cpp/README.md)), then run
  `cargo test -p bench -- --ignored`. PR CI does not build llama.cpp, so that
  step also skips `llama_cpp_logits_have_zero_kld_with_themselves_and_not_with_a_perturbed_copy`
  and passes `--exact`.

## 1. Download the models

Model files never go in the repository: `/models/` and `*.gguf` are listed in
[`.gitignore`](../../.gitignore). The `xtask` crate downloads the files pinned
in [`crates/xtask/models.toml`](../../crates/xtask/models.toml) into `models/`
and verifies each file's size and SHA-256:

```sh
cargo xtask models fetch --set ci
```

To [reuse downloads across worktrees](../../MODELS.md#reuse-downloads-across-worktrees),
add `--cache-dir "$HOME/.cache/scribe/models"` to the fetch command in each
checkout. Keep the default `models/` directory or use a distinct
`SCRIBE_MODELS` path for each checkout so reference dumps stay separate.

`--set ci` (the default) fetches the four GGUF files CI uses, about 810 MB in
total. `--set all` adds the large reference models; see
[MODELS.md](../../MODELS.md). Re-running is a no-op for files that are present
and valid. An existing file that fails the size check or the SHA-256 check
is left in place. The message includes the expected value and the actual
value. Delete that file and re-run. Downloads use `curl` 8.4.0 or later, which
must be on `PATH`. When stderr is a terminal, curl shows a progress bar.
A failed download is retried up to three times. If it still fails, or
the new bytes fail verification, `models/` has no partial file. See
[limits and recovery](../../MODELS.md#limits-and-recovery).

## 2. Run the ignored tests

Run `.agents/skills/verify-scribe/scripts/verify.sh model-test` for the
model tests and residency controls. It prints one `rss` line per way to open
the file (`mapped`, `owned` and `inspection`), and an `UNAVAILABLE` line for
each check that the platform cannot make. Any such line fails the run on Linux.
To run just the positive tests directly,
use the five commands below.

```sh
cargo test -p gguf -- --ignored --skip seeded_header_mutations_do_not_panic --exact
cargo test -p gguf -p cli --test conformance --test qwen3 --profile mutation -- --ignored --exact seeded_header_mutations_do_not_panic dump_logits_runs_the_pinned_qwen3_q8_0_file
cargo test -p cli --test info -- --ignored
cargo test -p model --test real_models -- --ignored --exact stories260k_refuses_a_token_past_its_context
cargo test -p tokenizer --test goldens -- --ignored
```

`--ignored` runs only the ignored tests. The second command uses the mutation
profile named above. Expected result, across all five commands:

```text
test card_matches_committed_goldens ... ok
test seeded_header_mutations_do_not_panic ... ok
test stories260k_every_header_prefix_is_an_error ... ok
test parses_qwen3_0_6b_q8_0 ... ok
test tensor_bytes_over_every_qwen3_tensor_is_a_lookup ... ok
test open_qwen3_does_not_resident_the_file ... ok
test owned_qwen3_holds_one_copy_of_the_file ... ok
test inspecting_qwen3_reads_only_the_header ... ok
test dump_logits_runs_the_pinned_qwen3_q8_0_file ... ok
test info_matches_the_ci_models ... ok
test stories260k_refuses_a_token_past_its_context ... ok
test vocabularies_match_the_llama_cpp_goldens ... ok
```

The lines above are the ignored `gguf`, `cli`, `model` and `tokenizer` tests. Cargo may print them in a
different order.

## 3. Compare Qwen3 with Hugging Face

Write the reference files first, about 5 GB in `models/`, with
[`cargo xtask reference`](../../tools/reference/README.md#one-command). Then run:

```sh
cargo test --release -p cli --test qwen3 -- --ignored transformers
```

It took 153 s on an arm64 Mac, needs up to 5 GB of memory, and writes 5 GB to the
temporary directory, which it removes. The first of the two tests accepts only
the dumps that its profile was calibrated with. Yours can differ
([what to do then](../../tools/reference/README.md#on-another-machine)). The
second one needs only the F32 GGUF, which is the same on every machine.

## 4. Compare the ways to split a prompt

With both files of Qwen3-0.6B in `models/`:

```sh
cargo test --release -p model --test real_models -- --ignored --nocapture qwen3
```

It runs the five ways at the same time, on five threads that share the weights,
first with the SIMD kernels and then with the scalar ones. It took 171 s and
6.3 GB on an arm64 Mac.

## 5. Regenerate the header-card goldens

Install `gguf==0.19.0` from
[`tools/requirements-gguf.txt`](../../tools/requirements-gguf.txt). From the
repository root, rewrite one golden:

```sh
python3 tools/gguf_dump.py models/stories260K.gguf \
  --out crates/gguf/tests/golden/stories260K.json
```

Repeat for `stories15M-q8_0`, `SmolLM2-135M-Instruct-Q8_0`, and
`Qwen3-0.6B-Q8_0`. The script checks `importlib.metadata.version("gguf")`
and exits 2 when the version is not 0.19.0. It writes `PATH.tmp` beside the
golden and replaces the golden only after `gguf-card accept` exits 0.
Running it again on the same file writes the same bytes. The Rust tests do
not run this script.

`verify.sh conformance` runs that script for each of the four models and
compares the output to the committed golden. It is not part of
`verify.sh all`. Without `gguf==0.19.0` importable, that step prints `SKIP`.
A skip does not verify the goldens.

## Keep models outside the repository

To keep a worktree's model directory outside the repository,
point `SCRIBE_MODELS` at that directory:

```sh
SCRIBE_MODELS=/path/to/models cargo test -p gguf -- --ignored --skip seeded_header_mutations_do_not_panic --exact
SCRIBE_MODELS=/path/to/models cargo test -p gguf --test conformance --profile mutation -- --ignored --exact seeded_header_mutations_do_not_panic
```

See [Configuration](../reference/configuration.md#scribe_models) for how the
path is resolved.

## 5. Fuzz the parser for ten minutes

`fuzz/` is not a workspace member. It needs a nightly toolchain,
`cargo-fuzz`, and `g++`. It does not change the stable pin in
`rust-toolchain.toml`. `fuzz/run.sh` exits if `g++` is not on `PATH`.
From the repository root, after the CI models are on disk:

```sh
cargo +nightly install cargo-fuzz
bash fuzz/run.sh
```

The script copies each CI header into `fuzz/corpus/parse/` and runs

```sh
ASAN_OPTIONS=quarantine_size_mb=64 cargo +nightly fuzz run parse -- -rss_limit_mb=512 -timeout=10 -max_total_time=600
```

After a successful parse, the target reads every metadata value and array
element, looks up every tensor's bytes and renders the header card. It also
reads every input with `GgufHeader`, which must give the same error, or the same
tensors and card. A header on
its own fails to parse, because its tensor data is missing, so the two committed
synthetic files are what reaches that part.

`-rss_limit_mb=512` stops the process if it passes 512 MiB. AddressSanitizer
holds back freed memory, 256 MB by default, and `quarantine_size_mb=64` keeps
that from using up the limit. `-timeout=10`
stops an input that runs longer than 10 seconds. `-max_total_time=600` stops
the run after 600 seconds. A panic fails the run. PR CI runs the deterministic
mutation test in section 2. The [weekly workflow](../../.github/workflows/scheduled.yml)
fuzzes only the two synthetic files in a fresh directory.
