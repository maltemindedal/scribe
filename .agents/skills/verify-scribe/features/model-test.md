# Real-model parser test

The ignored test `parses_qwen3_0_6b_q8_0` parses Qwen3-0.6B-Q8_0 from a fully read buffer and checks its tensor count, metadata count, vocabulary size, and tensor shapes.

The ignored test `tensor_bytes_over_every_qwen3_tensor_is_a_lookup` opens the same file, in owned memory and then mapped, and checks that a byte lookup of every tensor matches the lengths in the tensor table.

The ignored test `open_qwen3_does_not_resident_the_file` maps the same file. It checks that VmRSS stays below the header size plus 32 MiB, that the mapping is read-only and private, and that `output_weight` is the `token_embd.weight` bytes. It prints one `rss mode=mapped` line with the measured KiB counts.

The ignored test `owned_qwen3_holds_one_copy_of_the_file` reads the same file with `GgufFile::open`. VmRSS must grow by more than half of the file and by less than the file, the header and 32 MiB. Where `/proc` is available, the model must not be mapped and RssFile must not grow with it. It prints one `rss mode=owned` line.

The ignored test `inspecting_qwen3_reads_only_the_header` opens the same file with `GgufHeader`. VmRSS must stay below the header size plus 32 MiB, and the last tensor must end at the end of the file. It prints one `rss mode=inspection` line.

The ignored test `card_matches_committed_goldens` compares `card::to_json` with `crates/gguf/tests/golden/<stem>.json` for the four CI models, each parsed from a slice, in owned memory, mapped, and with `GgufHeader`. The last must read up to the end of the tensor infos and no further.

The ignored test `seeded_header_mutations_do_not_panic` copies each of those headers and runs 3000 seeded mutations through `Gguf::parse`. It passes when every call returns. It does not count how many buffers parse. `verify.sh model-test` and CI run this test, and the Qwen3 one below, with `--profile mutation`. That profile inherits release and keeps overflow checks and debug assertions. The other ignored tests stay on the debug profile.

The ignored test `stories260k_every_header_prefix_is_an_error` checks that `stories260K.gguf` parses, and that every prefix of its header, including the exact header, is an error. If that header is longer than 64 KiB, the test fails before the loop.

The ignored test `info_matches_the_ci_models` in the `cli` crate runs `scribe info` on the four CI models. It compares the JSON with the header cards, checks the tensor count of every type, and compares the text for `stories260K` with `crates/cli/tests/golden/stories260K.txt`. It needs `python3`.

The ignored test `dump_logits_runs_the_pinned_qwen3_q8_0_file` in the `cli` crate runs `scribe dump-logits` on Qwen3-0.6B-Q8_0 at 17 positions. It checks the top token of every position against llama.cpp, the names and shapes of the 479 tensors, and that an id outside the vocabulary is refused before anything is written. It runs the file with the scalar kernels and again with the SIMD ones, and every tensor must have the same bytes. It needs about 1.3 GB of memory.

The ignored test `stories260k_refuses_a_token_past_its_context` in the `model` crate fills the 128 positions of `stories260K.gguf` through a `Session`, and checks that one more token is refused.

Two more tests in `crates/cli/tests/qwen3.rs`, `qwen3_agrees_with_transformers_at_every_layer` and `qwen3_continues_a_prompt_as_transformers_does`, need what `cargo xtask reference` writes, and so does `qwen3_has_the_same_bits_for_every_split` in the `model` crate. `qwen3_q8_0_agrees_with_llama_cpp` and `qwen3_q8_0_continues_a_prompt_as_llama_cpp_does` hold for one platform. This mode skips all of these, and `test` lists them as ignored.

The ignored test `vocabularies_match_the_llama_cpp_goldens` in the `tokenizer` crate loads the vocabularies of Qwen3-0.6B and SmolLM2-135M. It compares the ids of every line of `tests/golden/tokenizer/<stem>.jsonl` and of every code point in `<stem>.sweep.txt`, and decodes the ids of the lines and of 5,000 random texts back to the text. SmolLM2 loses the bytes that it has no token for, in 8 texts of the corpus. It also checks the stop tokens, the tokens that are never sampled, and the error for the two stories models.

## Sub-features

- `parse-qwen3` runs `parses_qwen3_0_6b_q8_0`, which reports `ok`.
- `tensor_bytes_over_every_qwen3_tensor_is_a_lookup` checks the 310 lookups and their combined byte count.
- `resident-qwen3` runs `open_qwen3_does_not_resident_the_file`, which reports `ok` and prints the `rss mode=mapped` line.
- `resident-owned` runs `owned_qwen3_holds_one_copy_of_the_file`, which reports `ok` and prints the `rss mode=owned` line.
- `resident-inspection` runs `inspecting_qwen3_reads_only_the_header`, which reports `ok` and prints the `rss mode=inspection` line.
- `resident-qwen3-eager` runs that same test with `SCRIBE_EAGER_READ=1`. The test maps with `MapOptions { populate: true }`. That prefaults the file inside `map_with`, the resident-set assertion fails, and the process exits non-zero. Where the flag does nothing (see `crates/mapfile/src/lib.rs`), the test reads the mapping `map_with` returned and the same assertion fails.
- `card-goldens` runs `card_matches_committed_goldens`, which reports `ok`.
- `header-mutations` runs `seeded_header_mutations_do_not_panic`, which reports `ok`.
- `stories260k-prefixes` runs `stories260k_every_header_prefix_is_an_error`, which reports `ok`.
- `info-models` runs `info_matches_the_ci_models`, which reports `ok`.
- `stories260k-context` runs `stories260k_refuses_a_token_past_its_context`, which reports `ok`.
- `qwen3-q8_0` runs `dump_logits_runs_the_pinned_qwen3_q8_0_file`, which reports `ok`.
- `tokenizer-goldens` runs `vocabularies_match_the_llama_cpp_goldens`, which reports `ok` and prints one `goldens model=` line per model with the number of lines compared.

## How to get to it (user POV)

- Run the five `cargo test` commands in section 2 of `docs/guides/running-the-model-tests.md`.
- To see the `rss ` lines, add `--nocapture` to the debug command.

## Driving it with verify.sh

Preconditions:

- `verify.sh models` passed, so the four CI GGUF files are in the models directory.

- **Run.** Run `verify.sh model-test`. The output shows `PASS parses_qwen3_0_6b_q8_0 passes`, `PASS tensor_bytes_over_every_qwen3_tensor_is_a_lookup passes`, `PASS open_qwen3_does_not_resident_the_file passes`, `PASS owned_qwen3_holds_one_copy_of_the_file passes`, `PASS inspecting_qwen3_reads_only_the_header passes`, `PASS card_matches_committed_goldens passes`, `PASS seeded_header_mutations_do_not_panic passes`, `PASS stories260k_every_header_prefix_is_an_error passes`, `PASS info_matches_the_ci_models passes`, `PASS stories260k_refuses_a_token_past_its_context passes`, `PASS vocabularies_match_the_llama_cpp_goldens passes`, `PASS dump_logits_runs_the_pinned_qwen3_q8_0_file passes`, `PASS resident-set report in <mode> mode` for `mapped`, `owned` and `inspection`, and `PASS eager populate of the model file fails the resident-set check`.
- **Proof.** `model-test.stdout`, `model-test-mutation.stdout`, `model-test.rss`, and `model-test-eager.exit` in the artifacts directory. `model-test.rss` has the three `rss ` lines, one per mode. `model-test.unavailable` lists the checks that the platform cannot make. `model-test-eager.exit` is 101. The transcript must identify the failed resident test and the VmRSS growth assertion.

## Gotchas

- An `UNAVAILABLE` line names a mode and a check that this platform cannot make, such as reading `/proc/self/smaps` or `RssFile`. Report it as not checked there. On Linux every check is available, so such a line fails the run.
- The three resident-set tests are separate programs, because memory that one test had freed could still count for the next.
- Without the four CI models the tests fail rather than skip. Run `models` first.
- `SCRIBE_MODELS` must be the same for both `models` and `model-test`.
- `SCRIBE_EAGER_READ` is the negative run only. A normal `model-test` sets it for the eager invocation and leaves the passing invocation unset.
- The resident-set bound is the header size plus 32 MiB. The file is 624460 KiB and the header is 5812 KiB. Five runs on the machine that added the test grew RssFile by 5312 KiB and VmRSS by 5356 KiB, with no spread. Touching the 512-byte norm tensor added 64 KiB each run. Mapping with `populate: true` prefaults the file and is far above the bound.
