# CLI reference

The `scribe` binary is built from the `cli` package
([`crates/cli/src/main.rs`](../../crates/cli/src/main.rs)). Run it through
Cargo with `cargo run -p cli -- <ARGS>`, or directly as `target/debug/scribe`
after `cargo build`.

```text
Usage: scribe <COMMAND>
```

`dump-logits` is the only command. Planned commands are tracked on the
[roadmap](https://github.com/maltemindedal/scribe/issues/1).

## Options

| Option | Effect | Exit code |
|---|---|---|
| `-h`, `--help` | Prints the help text to stdout. | 0 |
| `-V`, `--version` | Prints `scribe <version>`, for example `scribe 0.1.0`. The version comes from the workspace `Cargo.toml`. | 0 |
| _(no arguments)_ | Same as `--help`. | 0 |

## Errors

Any first argument that is not an option above or a command is rejected:

```text
$ scribe foo
error: unknown command 'foo'
```

The error and the help text go to stderr, and the exit code is 1.

After `--help` or `--version`, further arguments are ignored.

## `dump-logits`

```text
scribe dump-logits <MODEL> --ids <IDS> --dump-dir <DIR>
```

Runs token ids through a model from position 0 and writes the logits of every
position and every activation to a directory that `compare` can read. It is for
checking the numerics, for example with the
[generated test model](../../tools/tiny-model/README.md).

| Argument | Meaning |
|---|---|
| `<MODEL>` | A GGUF file. Only the `llama` architecture with F32 weights loads. Without `output.weight`, the output uses the token embedding. |
| `--ids <IDS>` | Token ids separated by commas or whitespace, such as `1,2,3`. |
| `--dump-dir <DIR>` | Output directory, created if needed. Files with the same names are overwritten. |

All three are required, in any order. On success it prints one line and exits 0:

```text
wrote 41 activations and logits [100 x 17] to /tmp/scribe-17
```

The directory holds `index.tsv` and one raw little-endian `f32` file per
tensor, under llama.cpp's names
([format](../../tools/llama.cpp/README.md#one-command)): `attn_norm`, `Qcur`,
`Kcur`, `Vcur`, `kqv_out`, `attn_out`, `ffn_inp`, `ffn_norm`, `ffn_gate`,
`ffn_up`, `ffn_swiglu`, `ffn_out` and `l_out`, each with `-<layer>`, then
`result_norm`, `result_output` and `logits`. `Qcur` and `Kcur` are the values
after RoPE.

Three more files record the run, for [`accept`](../../tools/llama.cpp/README.md#accepting):
`tokens.txt` with the ids, `BUILD_INFO` with the compiler, target, instruction
set, threads, architecture, numerical mode and the SHA-256 of `<MODEL>`, and
`SHA256SUMS` for all the other files.

Errors go to stderr as `error: <message>` with exit code 1. The model and the
ids are checked before anything is written. The command rejects:

- a file that is not valid GGUF, or another architecture;
- a missing or out-of-range metadata value, any `llama.*` key it does not
  read, such as `llama.rope.scaling.type`, and any `prism.hadamard.*` or
  `general.tensor_extra.*` key;
- one file of a model that is split into several (`split.count` above 1);
- a missing tensor, a wrong shape, a type other than F32, and any tensor the
  forward pass would ignore, such as `rope_freqs.weight`;
- no ids, more ids than `llama.context_length`, and an id outside the
  vocabulary.
