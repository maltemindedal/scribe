# Architecture overview

Scribe is a Cargo workspace of eleven crates. Each crate owns one layer of an
LLM inference engine. Today the GGUF parser, owned and mapped files, and
the align-1 block structs are implemented. `model` runs an `f32` and Q8_0 forward
pass with a KV cache for `llama` and `qwen3` files, with NEON or AVX2 for the `f32`
operations. `xtask` fetches pinned models, and
`bench` compares reference dumps. `tokenizer` turns text into ids and back for
byte-level BPE models. The `scribe` binary has three commands, `info`,
`dump-logits` and `tokenize`. `sampler` picks tokens and matches stop strings, but no command
uses it yet. The engine and server crates are stubs whose
boundaries are fixed in their manifests and crate docs.

The project goal, milestones and build order live in the
[roadmap](https://github.com/maltemindedal/scribe/issues/1).

## Crates

| Crate | Owns | Status |
|---|---|---|
| `gguf` | GGUF file parsing, mmap, tensor views | Header parser, files in owned memory or mapped (both through `mapfile`), and per-tensor byte and block views ([reference](../reference/gguf-parser.md)). |
| `mapfile` | Bounded owned file reads, and a read-only private mapping; the only `mmap` call | `read_file`, `Mapped::open`, the advise and lock calls. One `unsafe` block. |
| `tokenizer` | BPE (later SentencePiece) tokenizer, chat templates | Loads the vocabulary, merges and special tokens of byte-level BPE files with the defaults of the pinned llama.cpp, [encodes](../tokenizer.md#encoding) a text as llama.cpp does, and [decodes](../tokenizer.md#decoding) ids to bytes. A streaming decoder, SentencePiece and chat templates are not built. |
| `kernels` | Block types, scalar and SIMD kernels, thread pool | Align-1 block structs and `cast_blocks`, and the operations the forward pass needs ([numerics](../numerics.md)): the vector operations in `f32`, scalar and with NEON or AVX2, picked at run time, and attention over the past of one KV head, which uses them. For Q8_0 there are the activation quantiser, the matrix product and an embedding row lookup, all scalar. Conversions between `f16`, `bf16` and `f32`, and `dequantize_row` for F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K to Q6_K and Q8_K. `model` uses it for F32, F16 and BF16. SIMD kernels for Q8_0, products with other quantised types and the thread pool are not built. |
| `model` | Model config, weights, forward pass, KV cache | Config and tensor check for `llama`, `qwen2` and `qwen3` files. Weights, KV cache, memory budget and forward pass for `llama` and `qwen3` files with F32, F16, BF16 and Q8_0 matrices. Q8_0 matrices are applied without decoding them. It does not run `qwen2`, other types or `rope_freqs.weight`. |
| `sampler` | Logit processing and token sampling | The sampling chain with a seeded draw, and stop strings with holdback. Not connected to `model`. |
| `engine` | Slots, prefix cache, scheduler | Stub |
| `server` | HTTP server and OpenAI-compatible API | Stub |
| `bench` | Benchmarks, and comparison against reference dumps: the dump reader and its evidence files, NMSE and logit KL divergence, and versioned acceptance profiles for llama.cpp and Hugging Face references. `compare` reports and `accept` decides ([how](../../tools/llama.cpp/README.md#accepting)). It compiles the SHA-256 source file of `xtask` by path. | Comparison tools and three profiles; no benchmarks yet |
| `xtask` | Developer tasks run as `cargo xtask` | `models fetch` ([MODELS.md](../../MODELS.md)), `docs-check`, `pr-check` and `reference` ([Hugging Face dumps](../../tools/reference/README.md)) implemented |
| `cli` | The `scribe` binary | `info`, `dump-logits`, `tokenize`, `--help` and `--version` ([reference](../reference/cli.md)) |

_As of 2026-10; source of truth: each crate's `Cargo.toml` `description` and
`src/lib.rs` (or `src/main.rs`) doc comment._

`gguf` depends on `kernels` and on `mapfile`. `mapfile` depends on `memmap2`
(which depends on `libc`) and on no workspace crate. `model` depends on
`gguf` and `kernels`. Its tests also use `bench`. `cli` depends on `bench`,
`gguf`, `model` and `tokenizer`; it takes the dump writer from `bench`, so `scribe` writes
the format `compare` reads. `tokenizer` depends on `gguf`. No other crate depends on another, and the
crates.io packages `memmap2` and `libc` are the only third-party
dependencies outside tests. The tests of `tokenizer` use `fancy-regex`, which
adds `aho-corasick`, `bit-set`, `bit-vec`, `memchr`, `regex-automata` and
`regex-syntax` to `Cargo.lock`. The tests of `gguf` and `model` also enable the `kernels` feature `testing`,
which adds a `Block` whose id is not a ggml type and a table of kernels that counts its calls. See [ADR
0003](decisions/0003-mmap-and-align-1-blocks.md) and [ADR
0004](decisions/0004-mapfile-and-safe-open.md).

## Boundaries enforced in code

Some rules are already written into the crates, ahead of the code they
constrain:

- **`unsafe` is confined.** `unsafe` is allowed in `kernels` and `mapfile`
  and nowhere else. The workspace lint `unsafe_code = "forbid"` applies to
  every crate whose manifest has `[lints] workspace = true`, including that
  crate's binaries and tests. `forbid` cannot be relaxed, so
  `#[allow(unsafe_code)]` in those crates is error E0453. Each of those
  crates also has `#![forbid(unsafe_code)]`.
- **The two exceptions cannot drift.** Cargo cannot override one key of an
  inherited lint table, so `kernels` and `mapfile` copy the workspace tables
  with `unsafe_code` left out. A manifest with no `[lints]` table gets no
  workspace lints and no diagnostic.
  [`crates/xtask/tests/lint_policy.rs`](../../crates/xtask/tests/lint_policy.rs)
  fails when a member neither inherits the workspace lints nor is one of the
  two crates with matching tables.
- **`mapfile` cannot see parsed types.** It depends on no workspace crate.
  A `Gguf` that borrows the mapping cannot be stored next to it there, and
  `gguf` cannot extend the borrow, because that needs `unsafe`
  ([ADR 0004](decisions/0004-mapfile-and-safe-open.md)).
- **`unsafe` operations are explicit.** The workspace lint
  `unsafe_op_in_unsafe_fn = "deny"` requires an `unsafe` block around every
  unsafe operation, even inside an `unsafe fn`.
- **Dependencies are listed.** `ALLOWED` in `lint_policy.rs` lists what each
  crate may depend on, for each kind of table. `THIRD_PARTY` lists the crates.io
  packages, each with what it brings in. The test checks the manifests, and also
  the graph that Cargo resolves with all features for all platforms. So a
  renamed, optional, target-specific, build or dev dependency needs an entry,
  and so does a package that a new version of a listed one would bring in.
- **Some boundaries do not depend on that list.** The same test
  ([`graph.rs`](../../crates/xtask/tests/lint_policy/graph.rs)) follows the graph,
  also through other crates, and fails when:
  - `mapfile` reaches any workspace crate;
  - `kernels` reaches `gguf` or `model`;
  - `engine` reaches `server`, or a crates.io package other than `memmap2` and
    `libc`. That excludes every HTTP and JSON package. It cannot see HTTP or JSON
    code written in `engine` itself;
  - a crate other than `server` has `serde_json` as a direct dependency;
  - a crate other than `bench` and `xtask` ships one of those two. Tests may use
    them. The one reviewed exception is `cli`, which takes the dump writer from
    `bench`.

## The GGUF parser

`gguf::Gguf::parse` takes a `&[u8]` and returns a structure that borrows from
it. `GgufFile` owns the bytes of a file, parses them once, and keeps a tensor
table for later lookups. `bytes` returns them so a caller can parse metadata
once. The parser takes the header in four steps:

1. **Header:** magic, version, tensor count, metadata count.
2. **Metadata:** key-value pairs. Scalars are decoded; arrays are kept as
   element type, length and byte range, and decoded lazily by typed
   iterators.
3. **Tensor infos:** name, dimensions, ggml type and offset for each tensor.
   Byte size is computed from the type's block size and bytes per block.
4. **Layout check:** when the file has tensors, the tensor data blob starts
   at the next multiple of the alignment. Tensors are packed in info order
   without gaps, and every tensor's data lies inside the input.

Every count is checked against the remaining bytes and against a
[limit](../reference/gguf-parser.md#limits) before allocating, so the memory and
the work for a hostile header are bounded whatever the length of the file. The
parser reads through a small internal trait, so bytes in memory and a file that is
read piece by piece have the same rules
([ADR 0007](decisions/0007-bounded-header-inspection.md)). The parser is written against llama.cpp's `gguf.cpp` rather than
the GGUF spec prose, and the ggml type table is copied from `ggml.h`
([issue #7](https://github.com/maltemindedal/scribe/issues/7)). The full rule
list is in the [GGUF parser reference](../reference/gguf-parser.md#validation-rules).

### Where the bytes live

Three ways to open a file are kept apart:

- **Loading weights:** `GgufFile::open` reads the file into memory that it
  owns, up to a limit. This is the default, and `scribe dump-logits` uses it.
- **Mapping weights:** `GgufFile::map` is an explicit choice, under the
  mapping's [file contract](../reference/gguf-parser.md#file-contract).
- **Inspection:** `GgufHeader` reads only the header, into memory that it owns,
  and gives no access to weights. `scribe info` uses it.

The [reference](../reference/gguf-parser.md#opening-a-file) compares the first
two, and [ADR 0005](decisions/0005-owned-weight-storage.md) has the reasons.

## The forward pass

`model::ModelConfig::from_gguf` reads the hyperparameters under the file's
architecture prefix, with the defaults of the pinned llama.cpp. The
architecture, not the file, sets the RoPE pairing, QK-norm and the Q/K/V
biases. `check_tensors` then compares every tensor's name, shape and type with
the config. It reads only the header.

GGUF has no key for tied embeddings. For all three architectures a file
without `output.weight` is a tied model, as in llama.cpp. So a file that lost
the tensor also reads as tied, unless its metadata says it is one part of a
split model. To detect the loss, check the file against a config with
`tied_output` set to false.

`model::Model::load` takes the bytes of a GGUF file and runs both steps. It
rejects a valid model that the pass cannot run yet, and only then copies the
weights into owned vectors. It keeps the blocks of a Q8_0 matrix, and decodes the
other types to `f32` with `kernels::dequantize_row`. So a `Model`
does not borrow the file, and an unsupported type is reported, with every other
one in the file, before the first weight is copied. A tied
model keeps one copy of the embedding, which is also its output matrix. An unknown tensor is an error. So is an
unknown key under the architecture prefix, and any other key known to change
the result in llama.cpp. Ignoring one would give wrong numbers without a crash.

A `Session` is one sequence of tokens: its KV cache, the buffers of a pass, and
the logits. It borrows the `Model`, which never changes, so one model can have
several sessions. `Session::forward(tokens, pos0, logits_for)` serves prefill and
decoding on one thread:

- `pos0` has to be where the cache ends. A gap, an overlap, an unknown token id or
  a full context is an error, found before anything is computed, and it leaves the
  session as it was.
- A long input runs in chunks of `n_batch` tokens (512 by default). A chunk counts
  as part of the sequence only when it is complete in every layer.
- `logits_for` names the rows whose logits are wanted: none, the last or all. The
  output matrix runs only for those.
- `kv_truncate(n)` forgets every position from `n` on.

The cache holds K after RoPE and V in `f32`, as `[kv_head][position][head_dim]` for
each layer. The past of a KV head is one slice, and all query heads that share it
read it together. Query head `h` reads KV head `h / (n_head / n_head_kv)`.
[Attention](../numerics.md#attention) holds no matrix of scores, and gives the same
bits however the tokens were split.

`forward_traced` also hands each intermediate result to a callback
under llama.cpp's name for it. The callback borrows the buffer that the pass
computed into. Nothing is copied or allocated for it, so an empty callback costs
nothing.

### Memory

`Budget::new` adds up what a process with one session needs, from the config and
`Limits`, before any of it is allocated. `Session::new` starts with the same check.
A sum that overflows, or one above `Limits::max_bytes` (8 GiB by default), is an
error with the numbers in it.

| Part | Bytes |
|---|---|
| File | Given by the caller, while the bytes of the file are still in memory |
| Weights | Q8_0 as in the file, everything else 4 per value. `weight_bytes` reads it from the header. |
| KV cache | `2 * n_layer * n_head_kv * head_dim * n_ctx * 4` |
| Scratch | The buffers for a chunk of `n_batch` tokens |
| Logits | `logit_rows * n_vocab * 4` |
| Tokenizer, queues | Given by the caller. 0 by default, because nothing that runs a model has them yet. |
| Headroom | 64 MiB by default, for the program, the allocator and the tables of the file |

`n_ctx` is 2,048 by default, and never more than the model's context. In Qwen3-0.6B
a position takes 224 KiB, so the cache takes 448 MiB at 2,048 positions and
8.75 GiB at the model's 40,960. The scratch buffers take 76 KiB for one token and
38 MiB for a chunk of 512.

A Q8_0 matrix is applied to its activation in Q8_0
([rules](../numerics.md#q8_0-rules)). The first Q8_0 matrix that needs an
activation quantises it, and Q, K and V share the result, as do gate and up.
Everything else in the pass is `f32`.

`Model::load` takes the [kernels](../numerics.md#simd-kernels) for the CPU, and
the pass uses them for its vector operations in `f32`. The Q8_0 matrix product,
the RoPE angles and a few steps of [attention](../numerics.md#attention) are scalar.

`llama` and `qwen3` share this path. A `qwen3` layer also normalises each head of
Q and K with an RMSNorm of `head_dim` weights, before RoPE, and pairs element `i`
with `i + head_dim / 2`. The width of attention is `n_head * head_dim`, which is
not `n_embd` in Qwen3-0.6B.

## Verification

Correctness is checked by tests, and performance is never measured in CI
([ADR 0002](decisions/0002-correctness-only-ci.md)). CI runs on x86-64 Linux
and arm64 macOS. Tests that need real model files are `#[ignore]`. CI fetches
the pinned models and runs those tests. It skips the six that need
reference files or hold for one platform, which run locally
([Running the model tests](../guides/running-the-model-tests.md)).

`cargo xtask docs-check`, which `cargo test --workspace` also runs, compares
prose with the code. It reads untracked files and `.agents/`, skips symlinks,
and excludes the reference checkout and build output at `tools/llama.cpp/src/`
and `tools/llama.cpp/build/`.

Each platform-specific fact is stated in one file, and other files link
to it. Sentences about crate dependencies
match `Cargo.toml` and `Cargo.lock`, and counts of ignored tests match the
`#[ignore` attributes. The rules and the owner table are in
[`crates/xtask/src/docs.rs`](../../crates/xtask/src/docs.rs).

[`requirements.toml`](../../crates/xtask/requirements.toml) links critical rules
to their issue, their owner and two tests, which `cargo test --workspace` runs
([how](../../CONTRIBUTING.md#crate-boundaries-and-critical-requirements)).
Today it holds rules of the GGUF ranges and the block layouts.

The forward pass is compared with committed llama.cpp results for a
[generated model](../../tools/tiny-model/README.md) in the ordinary test run.
The same tests run the wrong RoPE pairing and the wrong KV-head mapping, and
require both to fail. A generated Qwen3 model is compared with committed
[Hugging Face results](../../tools/reference/README.md#the-generated-qwen3-model)
in the same way. Qwen3-0.6B itself is compared with Hugging Face at every layer,
and over 64 greedy tokens, by two tests that only run locally.

`card_matches_committed_goldens` compares `card::to_json` with the four files
in `crates/gguf/tests/golden/`. `tools/gguf_dump.py` regenerates one golden
from a model file. The scalar dequantisers are compared with
[gguf-py's results](../../crates/kernels/tests/golden/README.md) in the
ordinary test run. `fuzz/` at the repository root is a cargo-fuzz target for
`Gguf::parse`, the accessors of a parsed file, the header card, and
`GgufHeader`, which has to agree with `Gguf::parse`. The
workspace `exclude` list contains `fuzz` and `research`. Only the weekly
workflow builds `fuzz`, and CI does not build `research`.

## Decisions

- [0001: Rust 1.99 as the minimum toolchain](decisions/0001-rust-1-99-toolchain-floor.md)
- [0002: CI checks correctness only](decisions/0002-correctness-only-ci.md)
- [0003: Map GGUF files with memmap2, and keep blocks align-1](decisions/0003-mmap-and-align-1-blocks.md)
- [0004: Confine mmap to mapfile, and make open a safe function](decisions/0004-mapfile-and-safe-open.md)
- [0005: Load weights into owned memory, with the mapping as an option](decisions/0005-owned-weight-storage.md)
- [0006: Fix the summation order of Q8_0 products](decisions/0006-q8-0-summation-order.md) (built for the scalar kernels)
- [0007: Read a header without mapping it, within limits](decisions/0007-bounded-header-inspection.md)
