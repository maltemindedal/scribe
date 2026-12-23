# scribe and gguf-card

The `scribe` binary prints version and help, `info` prints a GGUF header, `tokenize` prints the token ids of a text, and `dump-logits` runs a Llama or Qwen3 model on token ids. The development tool `gguf-card` reads GGUF files and binary witnesses.

## Sub-features

- `cli-card` checks `dump` against the literal JSON in `crates/gguf/tests/conformance.rs` and `header` against the first 256 bytes of `fuzz/corpus/parse/minimal`. The synthetic witness sent to `accept` must produce identical JSON. Sending just `SWR1` must give exit 1, empty stdout and `error: invalid witness: truncated` on stderr.
- `cli-dump-logits` runs `scribe dump-logits` as a process on the [generated model](../../../../tools/tiny-model/README.md). It compares 1 and 17 positions with the committed llama.cpp results, and checks the printed logits, a generated Qwen3 model, a changed weight, a missing tensor, a wrong shape, an out-of-range id, a closed pipe and bad arguments.
- `cli-info` runs `scribe info` as a process on a small file that the test generates. It compares the text and `--json` output with literals and reads the JSON with Python. It checks control characters, empty tensors, byte totals, bad arguments, truncated files, a closed pipe, every ggml type and a 1 TiB sparse file.
- `cli-tokenize` runs `scribe tokenize` as a process on small vocabularies that the test generates. It checks the ids and pieces, both special-token options, stdin with its last newline, invalid UTF-8, control characters, escaped errors, bad arguments, a closed pipe and a 1 TiB sparse file.
- `cli-version` prints `scribe <workspace version>` to stdout and exits 0.
- `cli-help` prints help starting with `Usage: scribe <COMMAND>` for `-h`/`--help`.
- `cli-noargs` prints the same help with no arguments.
- `cli-unknown` prints `error: unknown command 'foo'` plus the help to stderr and exits 1.

## How to get to it (user POV)

- Try `cargo run -p gguf --bin gguf-card -- dump fuzz/corpus/parse/minimal`.
- Run `cargo run -p cli -- <ARGS>`, or `target/debug/scribe <ARGS>` after `cargo build`.

## Driving it with verify.sh

Preconditions:

- `verify.sh doctor` passes.
- `python3` is on `PATH` for `cli-info`. It needs no packages.

- **Drive both binaries.** Run `verify.sh cli`. Each sub-feature prints a `PASS` line, then `RESULT: PASS (cli)`.
- **Proof.** `cli-*.cmd`, `.stdout`, `.stderr` and `.exit` in the artifacts directory. `cli-card.stdout` records the integration test result. The test checks both streams and the exit code for each child process.

## Gotchas

- Only the first argument is read, except by `dump-logits`, `info` and `tokenize`. `scribe --version extra` still prints the version.
- The expected version is read from the root `Cargo.toml`, so a version bump needs no change here.
- When real commands land (for example `serve` for #36), add them here and to `verify.sh`.
