# CLI reference

The `scribe` binary is built from the `cli` package
([`crates/cli/src/main.rs`](../../crates/cli/src/main.rs)). Run it through
Cargo with `cargo run -p cli -- <ARGS>`, or directly as `target/debug/scribe`
after `cargo build`.

```text
Usage: scribe <COMMAND>
```

The commands are [`info`](#info) and [`dump-logits`](#dump-logits). Planned commands are tracked on the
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

## `info`

```text
scribe info [--json] <FILE>
```

Prints the metadata, the tensor table and a summary per tensor type of a GGUF
file. It maps the file and reads only the header, so the size of the weights
does not matter. While it runs, the
[file contract](gguf-parser.md#file-contract) of the mapping applies.

`--json` may come before or after the file. Any other option, a second file
and a missing file argument are errors. A path does not have to be UTF-8.
Write a path that starts with `-` as `./-name`.

```text
$ scribe info models/stories260K.gguf
GGUF version:       3
Alignment:          32
Architecture:       llama
Tensor data offset: 14176

Metadata: 19
  key                                     type           value
  tokenizer.ggml.tokens                   [string; 512]  ["<unk>", "<s>", "</s>", "<0x00>", ...]
  ...
  llama.attention.layer_norm_rms_epsilon  f32            1e-5

Tensors: 48 (dims in ggml order, offsets from the tensor data offset)
  name                      dims       type   bytes   offset
  token_embd.weight         [64, 512]  f32   131072        0
  ...

Types: 1 (1171200 bytes of tensor data)
  type  tensors    bytes    share  recognized  view  kernel
  f32        48  1171200  100.00%  yes         yes   full
```

- Metadata and tensors are in file order. An array shows its element type, its
  length and its first four elements. Other values are shown in full.
- `Architecture` is `general.architecture`, or `(not set)` when the file has
  no such string.
- Types are sorted by bytes, the largest first. Equal ones keep the file
  order. The bytes leave out the padding between tensors, and `share` is the
  percentage of their sum.

Three columns say how far Scribe supports a type:

| Column | Meaning |
|---|---|
| `recognized` | The parser knows the type's size and layout. This is always `yes`, because the parser rejects a file with any other type. |
| `view` | `yes` if a Scribe load hands out tensors of this type. It does for every type except `iq*`, `tq*`, `q8_1`, `q1_0`, `q2_0`, `mxfp4` and `nvfp4` ([ADR 0003](../architecture/decisions/0003-mmap-and-align-1-blocks.md)). |
| `kernel` | Which operations of the forward pass Scribe has for the type. `full`: all of them, today only for `f32`. `embedding_row`: only the lookup of an embedding row, today for `q8_0`. `model` runs only `f32` weights and does not use it, so such a model does not run. `none`: none of them. A type with `none` can still have a scalar dequantiser in `kernels`. That does not count, because it only decodes blocks and `model` does not use it. |

### Escaping

Strings from the file are written as JSON strings in both formats, so a file
cannot send control sequences to the terminal. `"` and `\` get a backslash,
and newline, carriage return and tab become `\n`, `\r` and `\t`. Every other
character from U+0000 to U+001F and U+007F to U+009F becomes `\u` and four
lowercase hex digits. So do these invisible characters, which can reorder, break or disguise text:
U+00AD, U+061C, U+200B to U+200F, U+2028 to U+202E, U+2060 to U+206F and
U+FEFF. All other text is raw UTF-8, including other invisible characters.

The text output leaves out the quotes around a key, a tensor name or the
architecture when it consists only of printable ASCII without spaces, `"` and
`\`. Error messages escape the same characters except `"`, also in the path.

A terminal wraps a long value onto the next line, where it can look like
another row. When that matters, use `--json`, or `scribe info <FILE> | less -S`,
which does not wrap.

### `--json`

One JSON object, with the fields in this order. Each entry of an array is an
object on its own line.

| Field | Value |
|---|---|
| `version`, `alignment` | Numbers |
| `architecture` | String, or `null` when the file has no such string |
| `tensor_data_offset` | Integer string |
| `metadata` | In file order: `key`, `type`, `value`. An array has `key`, `type` (`"array"`), `elem`, `len`, `head` instead, where `len` is an integer string and `head` holds the first four elements. |
| `tensors` | In file order: `name`, `dims`, `type`, `bytes`, `offset`. `dims` is an array of integer strings in ggml order. `bytes` and `offset` are integer strings. |
| `tensor_bytes` | Integer string, the sum of `bytes` over all tensors |
| `types` | In the order of the text output: `type`, `tensors` (number), `bytes` (integer string), `percent` (number with two decimals), `recognized` and `view` (booleans), `kernel` (string) |

- An integer string is a decimal integer in quotes, such as
  `"18446744073709551615"`. Many JSON readers round numbers above 2^53, so
  every 64-bit value is written this way, including `u64` and `i64` metadata.
  Smaller integers are numbers.
- A finite `f32` or `f64` is the shortest decimal number that reads back as
  the same value of that type. Read an `f32` as an `f32` to get the same bits.
- JSON has no other floats. They are the strings `"NaN"`, `"Infinity"` and
  `"-Infinity"`. The sign and payload of a NaN are lost.

This is not the [header card](gguf-parser.md#header-card) that `gguf-card`
prints, which has its own format.

### Exit codes

On success the command exits 0. Errors go to stderr as `error: <message>` with
exit code 1: bad arguments, a file that cannot be opened, a file that is not
[valid GGUF](gguf-parser.md#validation-rules), and output that cannot be
written. The file is checked before anything is printed. When the reader of a
pipe stops early, as in `scribe info model.gguf | head`, the command stops
without a message and exits 0.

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

It reads the whole model into memory, so changing the file afterwards does not
affect the run, and `BUILD_INFO` has the hash of the bytes that were used.

Errors go to stderr as `error: <message>` with exit code 1. The model and the
ids are checked before anything is written. The command rejects:

- a file over the [default limit](gguf-parser.md#opening-a-file) of 4 GiB,
  which no option raises, one that changes length while it is read, and a pipe
  or a device;
- a file that is not valid GGUF, or another architecture;
- a missing or out-of-range metadata value, any `llama.*` key it does not
  read, such as `llama.rope.scaling.type`, and any `prism.hadamard.*` or
  `general.tensor_extra.*` key;
- one file of a model that is split into several (`split.count` above 1);
- a missing tensor, a wrong shape, a type other than F32, and any tensor the
  forward pass would ignore, such as `rope_freqs.weight`;
- no ids, more ids than `llama.context_length`, and an id outside the
  vocabulary.
