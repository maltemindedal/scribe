# Generated test model

`tiny-model` writes `scribe-tiny-f32.gguf`, a 645 KB F32 `llama` model with
generated weights. It exists to check the forward pass against llama.cpp
without a download, a tokenizer or quantised weights (#98). It cannot produce
readable text.

From the repository root:

```sh
mkdir -p models
cargo run --locked -p model --example tiny-model -- models/scribe-tiny-f32.gguf
```

The bytes depend only on [`tiny_model.rs`](tiny_model.rs), which draws them
with integer arithmetic from a fixed seed. The SHA-256 is
`c70a6234f0f55b366105346fa5287993a20ef948cfcb7bcc4b8eb8a4170d9c1c`, and
`crates/model/tests/generator.rs` checks it. The file is gitignored. The tests
build the same bytes themselves, so they do not need it.

| Property | Value |
|---|---|
| Layers | 3 |
| Model width | 64 |
| Query heads, KV heads, head width | 8, 4, 12 (attention width 96) |
| FFN width | 160 |
| Vocabulary | 100, `tokenizer.ggml.model = "no_vocab"` |
| Context | 128 |
| Output | untied `output.weight` |
| RMSNorm epsilon, RoPE base | 1/1024, 500 (neither is llama.cpp's default) |

Every width is different, so swapping two dimensions changes a shape.

## Reference results

[`reference/`](reference) holds llama.cpp's output for the first 1 and 17 ids
in `tools/llama.cpp/tokens/scribe-tiny-f32-*.txt`: the output of every layer,
the final norm and the logits. The tests in `crates/model/src/tests.rs` and
`crates/cli/tests/dump_logits.rs` compare against them through
[`reference.rs`](reference.rs), which lists the names and shapes it expects
and checks each position on its own. `BUILD_INFO`, `tokens.txt` and
`SHA256SUMS` record how the results were made.

The profile `tiny-llama-f32` version 1 decides whether a dump of Scribe agrees
with them ([how](../llama.cpp/README.md#accepting)). `cargo test -p cli --test accept`
does all of this:

```sh
for n in 1 17; do
  cargo run -p cli -- dump-logits models/scribe-tiny-f32.gguf --ids "$(cat tools/tiny-model/reference/$n/tokens.txt)" --dump-dir /tmp/scribe-tiny/$n
done
cargo run -p bench --bin accept -- tiny-llama-f32 1 tools/tiny-model/reference /tmp/scribe-tiny
```

The tests that use `reference.rs` have two bounds of their own:

- `ACCEPT`, NMSE < 1e-4, was set before the first run. The wrong RoPE pairing
  and the wrong KV-head mapping must exceed it.
- `ROUNDING`, NMSE < 1e-9, was set after that run measured at most 3e-12. The
  correct pass must stay below it.

To compare every activation, not only the committed ones, build llama.cpp and
use `compare`:

```sh
tools/llama.cpp/run.sh scribe-tiny-f32
ref=models/reference/llama.cpp/scribe-tiny-f32/17
cargo run -p cli -- dump-logits models/scribe-tiny-f32.gguf --ids "$(cat $ref/tokens.txt)" --dump-dir /tmp/scribe-17
cargo run -p bench --bin compare -- $ref /tmp/scribe-17
```

`compare` only reports. It fails an activation at NMSE >= 1e-2, over all
positions together, so read its NMSE column.

## Changing the model

A change to `tiny_model.rs` changes the SHA-256, and `generator.rs` fails until
the reference is regenerated. Write the model again, run
`tools/llama.cpp/run.sh scribe-tiny-f32`, then for 1 and 17 copy
`l_out-*.f32`, `result_norm.f32`, `logits.f32` and `tokens.txt` into
`<new reference>/<len>/`, with the matching lines of `index.tsv` and `BUILD_INFO`
without its `bin=` line, which is a local path. In each directory run
`sha256sum -- *.f32 BUILD_INFO index.tsv tokens.txt > SHA256SUMS`.

`tiny-llama-f32` version 1 names the old model and the old results, so it then
needs a [new version](../llama.cpp/README.md#adding-a-profile). Keep the old
results for version 1, and put the new ones in a directory of their own. Then
point `reference.rs` and `crates/cli/tests/accept.rs` at that directory, and the
second also at the new version.
