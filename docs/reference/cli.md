# CLI reference

The `scribe` binary is built from the `cli` package
([`crates/cli/src/main.rs`](../../crates/cli/src/main.rs)). Run it through
Cargo with `cargo run -p cli -- <ARGS>`, or directly as `target/debug/scribe`
after `cargo build`.

```text
Usage: scribe <COMMAND>
```

The commands are [`info`](#info), [`dump-logits`](#dump-logits) and
[`tokenize`](#tokenize). Planned commands are tracked on the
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
file. It reads only the header, so the size of the weights does not matter. The
default [limits](gguf-parser.md#limits) of the parser apply, and no option
raises them.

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
| `kernel` | How the forward pass uses weights of the type. `full`: directly, today `f32` and `q8_0`. `decoded`: `model` turns them into `f32` while loading, today `f16` and `bf16`. `none`: `model` does not run them. A type with `none` can still have a scalar dequantiser in `kernels`. |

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
exit code 1: bad arguments, a file that cannot be opened, a pipe or a device (a
named pipe is opened first, which waits for a writer), a file that is not
[valid GGUF](gguf-parser.md#validation-rules), one whose header is over a
[limit](gguf-parser.md#limits), and output that cannot be
written. The file is checked before anything is printed. When the reader of a
pipe stops early, as in `scribe info model.gguf | head`, the command stops
without a message and exits 0.

## `dump-logits`

```text
scribe dump-logits <MODEL> --ids <IDS> [--all-positions] [--dump-dir <DIR>]
```

Runs token ids through a model from position 0 and prints the largest logits.
With `--dump-dir` it also writes the logits of every position and every
activation to a directory that `compare` can read. It is for checking the
numerics, for example with the
[generated test model](../../tools/tiny-model/README.md) or with
[Qwen3-0.6B in float32](../../tools/reference/README.md#accepting).

| Argument | Meaning |
|---|---|
| `<MODEL>` | A GGUF file of the `llama` or `qwen3` architecture. Its matrices can be F32, F16, BF16 or Q8_0. F16 and BF16 are decoded to `f32` while loading, and [Q8_0 runs as it is](../numerics.md#q8_0-rules). Its norms have to be F32. Without `output.weight`, the output uses the token embedding. |
| `--ids <IDS>` | Token ids separated by commas or whitespace, such as `1,2,3`. |
| `--all-positions` | Print a line for every position, and not only for the last. |
| `--dump-dir <DIR>` | Output directory, created if needed. Files with the same names are overwritten. It gets every position, with or without `--all-positions`. |

The model and `--ids` are required. The arguments can be in any order. On
success the command exits 0. It prints a line per position with the position and
its five largest logits as `id:logit`, separated by tabs, the largest first.
Equal logits are in the order of their ids, and a NaN comes before any number.
With `--dump-dir`, one more line follows:

```text
16	50:2.696906	64:2.351068	41:2.328799	68:2.2063825	97:1.9198759
wrote 41 activations and logits [100 x 17] to /tmp/scribe-17
```

The directory holds `index.tsv` and one raw little-endian `f32` file per
tensor, under llama.cpp's names
([format](../../tools/llama.cpp/README.md#one-command)): `attn_norm`, `Qcur`,
`Kcur`, `Vcur`, `kqv_out`, `attn_out`, `ffn_inp`, `ffn_norm`, `ffn_gate`,
`ffn_up`, `ffn_swiglu`, `ffn_out` and `l_out`, each with `-<layer>`, then
`result_norm`, `result_output` and `logits`. `Qcur` and `Kcur` are the values
after RoPE. A `qwen3` model also has `Qcur_proj` and `Kcur_proj`, before the
QK-norm, and `Qcur_normed` and `Kcur_normed`, between the QK-norm and RoPE.
Each file is written as soon as its tensor is computed, and `index.tsv` after the
last one. An interrupted run leaves no index, so `compare` cannot read half a dump.

Three more files record the run, for [`accept`](../../tools/llama.cpp/README.md#accepting):
`tokens.txt` with the ids, `BUILD_INFO` with the compiler, target, instruction
set, threads, architecture, numerical mode and the SHA-256 of `<MODEL>`, and
`SHA256SUMS` for all the other files. The mode is the
[kernels](../numerics.md#simd-kernels) of the run, `scalar`, `neon` or `avx2`,
then `-q8_0` if the pass applies any Q8_0 matrix and `-f32` if not. An example is
`neon-q8_0`, in which only the `f32` operations use NEON. Set
[`SCRIBE_FORCE_SCALAR=1`](configuration.md#scribe_force_scalar) for a scalar dump.

Before it reads the weights, it adds up the memory of the run
([parts](../architecture/overview.md#memory)) from the header, with the file and
the weights counted next to each other. A run that needs more than 32 GiB is an
error. Then it reads the whole model into memory, so changing the file afterwards
does not affect the run, and `BUILD_INFO` has the hash of the bytes that were used.

Once the ids are checked, one line on stderr says what the run takes without the
file. For `scribe-tiny-f32.gguf` at 17 positions with `--all-positions`:

```text
memory: 67846370 bytes (weights 642816, KV cache 19584, scratch 68306, logits 6800, headroom 67108864)
```

With `--all-positions` or `--dump-dir` the logits of all positions are in memory
together, and with `--dump-dir` the activations of a layer are too. Otherwise only
the last row of logits is computed. In a release build on an arm64 Mac, the F32 file
of Qwen3-0.6B at 1,000 positions with `--all-positions` took 39 s and 5.7 GB at its
peak, and the Q8_0 file at 17 positions took 1.5 s and 1.3 GB. macOS had not taken
the memory of the file back by then, so the peak is near the file and that line
together. An activation that is NaN, infinite or too large for Q8_0 gives
[NaN logits](../numerics.md#q8_0-rules), which are printed as such.

Errors go to stderr as `error: <message>` with exit code 1. The model and the
ids are checked before anything is written. The command rejects:

- a file over the [default limit](gguf-parser.md#opening-a-file) of 4 GiB,
  which no option raises, one that changes length while it is read, and a pipe
  or a device;
- a header over one of the default [limits](gguf-parser.md#limits), which no
  option raises either;
- a file that is not valid GGUF, or another architecture, such as `qwen2`;
- a missing or out-of-range metadata value, any key under the architecture's
  prefix that it does not read, such as `llama.rope.scaling.type`, and any `prism.hadamard.*` or
  `general.tensor_extra.*` key;
- one file of a model that is split into several (`split.count` above 1);
- a missing tensor, a wrong shape, a norm that is not F32, and any tensor the
  forward pass would ignore, such as `rope_freqs.weight`;
- a matrix of any other type, before any weight is decoded. For a type that is
  valid in such a file, such as Q4_K, the message names every type of the file
  that does not run. For one that is not, such as I32, it names the tensor;
- a run that needs more than 32 GiB of memory, before any weight is read;
- no ids, more ids than the `context_length` of the model, and an id outside the
  vocabulary, with its position.

## `tokenize`

```text
scribe tokenize <MODEL> [--ids|--pieces] [--add-special] [--parse-special] [--] [TEXT]
```

Prints the token ids of a text, the same as llama.cpp gives
([rules](../tokenizer.md#encoding)). It reads only the header of the model file,
so the size of the weights does not matter. The default
[limits](gguf-parser.md#limits) of the parser apply.

| Argument | Meaning |
|---|---|
| `<MODEL>` | A GGUF file with a [supported](../tokenizer.md#loading-a-vocabulary) byte-level BPE tokenizer. |
| `TEXT` | The text. Without it, the command reads stdin to the end, into memory. |
| `--ids` | Print the ids on one line, separated by commas. This is the default. `dump-logits --ids` takes such a line. |
| `--pieces` | Print a line per token: the id, a tab and [what the token stands for](../tokenizer.md#decoding), in quotes. |
| `--add-special` | Add the BOS and EOS tokens that the model asks for. |
| `--parse-special` | Turn the text of a control token, such as `<\|im_start\|>`, into that token. User-defined tokens, such as Qwen3's `<think>`, are found without it. |
| `--` | End of the options, for a text that starts with `-`. |

The options can be anywhere before `--`. `llama-tokenize` has both special-token
options on by default. Here they are off, so by default a text gives only its own tokens.

```text
$ scribe tokenize models/Qwen3-0.6B-Q8_0.gguf 'Hello, world!'
9707,11,1879,0
$ echo 'a 🌣' | scribe tokenize models/Qwen3-0.6B-Q8_0.gguf --pieces
64	"a"
11162	" \xf0\x9f"
234	"\x8c"
96	"\xa3"
198	"\n"
```

- **Stdin is taken as it is**, with the newline at its end. `echo` adds one, and
  `printf %s` does not.
- **An empty text** gives an empty line with `--ids`, and no output with `--pieces`.
- **Pieces** are written as Rust string literals, so neither the text nor the
  file can send control sequences to the terminal. `"` and `\` get a backslash.
  Newline, carriage return, tab and NUL become `\n`, `\r`, `\t` and `\0`. Other
  characters that are not printable, such as U+202E, and most combining marks
  become `\u{202e}`, with the number in hex. This covers every character that
  [`info` escapes](#escaping), in another spelling. A byte that is not
  part of a whole character in this token becomes `\xf0`.

On success the command exits 0. Errors go to stderr as `error: <message>` with
exit code 1: bad arguments, `--ids` together with `--pieces`, a file that
[`info`](#exit-codes) rejects, one without a supported tokenizer, a text or
stdin that is not UTF-8, with the offset of the first bad byte, and output that
cannot be written. The model is read before stdin. Paths and names from the file
are escaped like pieces, except for quotes and backslashes. When the reader of a pipe stops
early, the command stops without a message and exits 0.
