# Hugging Face reference dumps

Rungs 2 and 3 of the verification ladder (#20) compare Scribe with Hugging Face
`transformers` on Qwen3-0.6B, in float32 with eager attention. This directory
writes that reference, and an F32 GGUF with the same weights for Scribe to run.
It also has two small references that are committed: 64
[greedy tokens](#greedy-tokens) of Qwen3-0.6B, and the activations of a
[generated Qwen3 model](#the-generated-qwen3-model) that the ordinary tests use.

Never use a bf16 run of `transformers` as a reference. It differs by about 1e-2
relative even from a perfect engine.

## One command

Fetch the checkpoint (1.5 GB) and install the pinned packages once:

```sh
cargo xtask models fetch --set all
uv venv --python 3.13 /tmp/scribe-hf
uv pip install --python /tmp/scribe-hf/bin/python -r tools/reference/requirements.txt
```

On Linux add `--torch-backend cpu` to the last command, because the default
package there needs CUDA. Only Python 3.13 on macOS has been tried.

Then write everything:

```sh
cargo xtask reference --python /tmp/scribe-hf/bin/python
```

It took 26 s on an arm64 Mac and needs about 4 GB of memory and 8 GB of disk.
A second run needs up to 4.3 GB more, because a dump replaces the old one only
when it is complete.
It checks the checkpoint against `models.toml`, fetches the 726-byte
`config.json` of the same commit, and runs three scripts. Python runs offline.

| Script | Writes or checks |
|---|---|
| [`export_gguf.py`](export_gguf.py) | `models/Qwen3-0.6B-F32.gguf` |
| [`check_gguf.py`](check_gguf.py) | Every value in it against the checkpoint, bit by bit |
| [`hf_dump.py`](hf_dump.py) | `models/reference/hf/Qwen3-0.6B/<len>/` for 1, 17, 128 and 1,000 tokens |

`SCRIBE_MODELS` moves all of it. Nothing here is committed: `models/` is
gitignored. The files of a dump are those of the
[llama.cpp dumps](../llama.cpp/README.md#one-command). `BUILD_INFO` records the
versions, the `dtype`, the attention implementation, the threads and the
SHA-256 of the checkpoint and the config.

Two runs on the same machine gave identical `SHA256SUMS`, and 8 threads gave the
same tensors as 1. Another CPU or BLAS can round differently, and then the dump
is another reference. On macOS the BLAS is part of the system, so an update can
do that too. `BUILD_INFO` has the Python version without its patch number and no
version of the system, so neither changes the checksums when the tensors stay
the same.

## Token ids

The runs of 1, 17 and 128 use the ids that llama.cpp runs, in
[`tools/llama.cpp/tokens/`](../llama.cpp/tokens). The 1,000 ids in
[`tokens/`](tokens) continue them. They are the first 1,000 that this gives:

```sh
cat tools/llama.cpp/text.txt tools/reference/text.txt > /tmp/text.txt
tools/llama.cpp/build/bin/llama-tokenize -m models/Qwen3-0.6B-Q8_0.gguf -f /tmp/text.txt --ids
```

At 6 of the 1,000 positions the top two reference logits are less than 1e-2
apart. The smallest margin is 5.0e-4, at position 669.

## Tensors

A dump has 479 tensors, 17 per layer and three at the end. Shapes are in ggml
order, so `ne0` varies fastest. Every file is f32. `N` is the layer and `n` the
number of positions.

| Name | Shape | In `transformers` |
|---|---|---|
| `attn_norm-N` | 1024, n | Output of `input_layernorm` |
| `Qcur_proj-N`, `Kcur_proj-N` | 128, 16, n and 128, 8, n | Output of `q_proj` and `k_proj` |
| `Qcur_normed-N`, `Kcur_normed-N` | the same | Output of `q_norm` and `k_norm` |
| `Qcur-N`, `Kcur-N` | the same | Both after RoPE |
| `Vcur-N` | 128, 8, n | Output of `v_proj` |
| `kqv_out-N` | 2048, n | Input of `o_proj` |
| `attn_out-N` | 1024, n | Output of `o_proj` |
| `ffn_inp-N` | 1024, n | Residual after attention |
| `ffn_norm-N` | 1024, n | Output of `post_attention_layernorm` |
| `ffn_gate-N`, `ffn_up-N` | 3072, n | Output of `gate_proj` (before SiLU) and `up_proj` |
| `ffn_swiglu-N` | 3072, n | Input of `down_proj` |
| `ffn_out-N` | 1024, n | Output of `down_proj` |
| `l_out-N` | 1024, n | Output of the layer |
| `result_norm` | 1024, n | Output of the final norm |
| `result_output`, `logits` | 151936, n | Logits, twice, as in a llama.cpp dump |

The names are llama.cpp's, with three exceptions. llama.cpp calls Q and K `Qcur`
and `Kcur` both before the QK-norm and after RoPE, and its dump keeps the last.
So the projections have names of their own here, `Qcur_proj` and `Kcur_proj`.
Its Qwen3 graph gives the output of `o_proj` no name. `attn_out` is what
`scribe dump-logits` calls it.

## The F32 GGUF

For tests only. It has no tokenizer (`tokenizer.ggml.model = "no_vocab"`), so
`llama-perplexity` cannot use it. Its SHA-256 is
`a7139dfab8b25f251237c7fa9614d858fef2e4dfc6ab7c81b48bcd6221348bda`, and it has
2,384,218,528 bytes. The export needs no package and gives the same bytes on
every platform.

| Checkpoint, `model.layers.N.` | GGUF, `blk.N.` | Shape in ggml order |
|---|---|---|
| `input_layernorm` | `attn_norm` | 1024 |
| `self_attn.q_proj` | `attn_q` | 1024, 2048 |
| `self_attn.k_proj`, `self_attn.v_proj` | `attn_k`, `attn_v` | 1024, 1024 |
| `self_attn.o_proj` | `attn_output` | 2048, 1024 |
| `self_attn.q_norm`, `self_attn.k_norm` | `attn_q_norm`, `attn_k_norm` | 128 |
| `post_attention_layernorm` | `ffn_norm` | 1024 |
| `mlp.gate_proj`, `mlp.up_proj` | `ffn_gate`, `ffn_up` | 1024, 3072 |
| `mlp.down_proj` | `ffn_down` | 3072, 1024 |

`model.embed_tokens` is `token_embd` and `model.norm` is `output_norm`. Each name
ends in `.weight`.

- **Values.** bf16 is the upper half of an f32, so the conversion is exact.
- **Transpositions: none.** PyTorch stores `[out, in]` with `in` fastest. ggml
  writes the fastest dimension first, so the list of dimensions turns around
  and the bytes stay in place.
- **RoPE permutation: none.** `transformers` rotates element `i` with
  `i + head_dim / 2`. That is the NEOX pairing, which Scribe and llama.cpp use
  for `qwen3`. Only `llama` files need Q and K permuted, for the NORMAL pairing,
  and the export refuses any other architecture than `qwen3`.
- **Tied head.** The checkpoint also stores `lm_head.weight`. The export requires
  it to equal the embedding and leaves it out, which marks a tied model.

`check_gguf.py` shares no code with the export. It reads the checkpoint with
`safetensors`, widens it with torch, reads the GGUF with gguf-py, and takes each
tensor name from gguf-py's own table for Qwen3.

## Results

Measured on 2026-12-22 on arm64 macOS with `compare`, with the HF dump as the
reference and llama.cpp b11576. The rows give the largest NMSE of any tensor
over all positions together, and the mean KLD and equal top tokens of the logits.

| llama.cpp runs | Positions | Largest NMSE | Mean KLD | Same top |
|---|---|---|---|---|
| F32 GGUF, K and V in F32 | 1 | 4.2e-12 | 8.7e-12 | 100% |
| | 17 | 5.7e-11 | 7.2e-11 | 100% |
| | 128 | 4.1e-11 | 6.4e-11 | 100% |
| | 1,000 | 6.2e-10 | 1.8e-10 | 100% |
| Q8_0 GGUF, K and V in F16 | 1 | 2.9e-1 | 5.6e-1 | 0% |
| | 17 | 1.1e-1 | 4.1e-2 | 88.2% |
| | 128 | 2.5e-2 | 1.0e-2 | 95.3% |

The first four rows compare 394 of the 479 tensors by NMSE. They show that the
names, shapes, order and RoPE of the dump and the GGUF are right, because a
second engine gets the same numbers from the file. Another 84 are the three
exceptions above, in every layer, which llama.cpp does not write. The logits
have the KLD columns instead.

The Q8_0 rows are the quantisation drift, and no error of either side:

- The weights of the two files differ by an NMSE of at most 4.1e-4.
- With the F32 GGUF and llama.cpp's default flags, which round K and V to F16,
  the logits at 128 positions differ by an NMSE of 1.0e-6 at the worst
  position, with a mean KLD of 8.6e-7 and every top token the same. The output
  of layer 13 differs by 3.7e-6 at its worst.
- With the Q8_0 GGUF and K and V in F32, the drift stays: mean KLD 1.0e-2.
- Position 0 is the worst. Its last-layer output has an NMSE of 0.26 and its KLD
  is 0.56, but layers 13 and 26 there are within 1e-5. Without position 0
  the mean KLD at 128 positions is 6.1e-3.

So do not use the Q8_0 dumps to judge an f32 pass. With llama.cpp's default
flags, differences of about 1e-6 come from the reference.

## Accepting

The profile `qwen3-0.6b-f32` version 1
([bounds and calibration](../../crates/bench/profiles/qwen3-0.6b-f32-1.txt))
decides whether Scribe's `f32` pass agrees with the dumps. This runs all four
cases and then the [greedy tokens](#greedy-tokens):

```sh
cargo test --release -p cli --test qwen3 -- --ignored transformers
```

To see each step, write the test dumps yourself and run
[`accept`](../llama.cpp/README.md#accepting):

```sh
for n in 1 17 128 1000; do
  SCRIBE_FORCE_SCALAR=1 cargo run --release -p cli -- dump-logits models/Qwen3-0.6B-F32.gguf \
    --ids "$(cat models/reference/hf/Qwen3-0.6B/$n/tokens.txt)" --dump-dir /tmp/scribe-qwen3/$n
done
cargo run --release -p bench --bin accept -- qwen3-0.6b-f32 1 models/reference/hf/Qwen3-0.6B /tmp/scribe-qwen3
```

Measured on 2026-12-22 on arm64 macOS. The NMSE is the largest of any tensor over
all positions together. `accept` bounds every position by itself, and the worst
one was 5.1e-9, in `ffn_swiglu-1` at position 355 of 1,000.

| Positions | Largest NMSE | Same top |
|---|---|---|
| 1 | 8.0e-13 | 100% |
| 17 | 5.4e-11 | 100% |
| 128 | 4.4e-11 | 100% |
| 1,000 | 1.2e-10 | 100% |

#23 asks for an NMSE below 1e-4. The profile has 1e-6, because rounding K and V
to F16 gives 1.1e-5 and is not this computation.

A top token that is not the reference's is an error, unless it is part of a
near-tie: the profile's `bound.near_tie` is 1e-2, and the reference logit of the
other token has to be less than that below the largest. The report gives the
smallest margin, the number of positions below the bound and those that were
excused. None was.

### On another machine

The profile pins the `SHA256SUMS` of the four dumps, and those are from one arm64
Mac. The F32 GGUF and the token ids are the same everywhere. If the dumps of your machine have other checksums, `accept` refuses them
before it scores anything. That says nothing about Scribe. You can then:

- Run `compare` on both dumps. It reports the NMSE of every tensor and the KLD,
  and needs no checksum. It has no verdict for the bounds above.
- Copy the profile to a new version with the checksums of your dumps, and publish
  that ([how](../llama.cpp/README.md#adding-a-profile)). Never change version 1.

The greedy tokens and the generated model are committed, so their tests give the
same answer on every machine.

[`crates/bench/tests/hf_reference.rs`](../../crates/bench/tests/hf_reference.rs)
proves the gate with an NMSE bound of 1e-4. Equal dumps are accepted. A change
above the bound, another checkpoint, another config and other token ids are not.
By default it uses a small dump that `dump_format.py` writes. This runs the same
controls on the real dumps, in about a minute:

```sh
SCRIBE_HF_REFERENCE="$PWD/models/reference/hf/Qwen3-0.6B" cargo test --release -p bench --test hf_reference
```

## Greedy tokens

[`greedy/Qwen3-0.6B.txt`](greedy/Qwen3-0.6B.txt) has 64 tokens that
`transformers` gives in float32 after the 17 prompt ids of
[`tools/llama.cpp/tokens/`](../llama.cpp/tokens). Each is the token with the
largest logit after all the ones before it. The first lines record the run as
`BUILD_INFO` does, and `prompt=` has the prompt. Then there is a line per token:
its id, how far its logit is above the next one, and the id of that next token.

[`hf_greedy.py`](hf_greedy.py) writes it. It took 22 s on an arm64 Mac:

```sh
/tmp/scribe-hf/bin/python tools/reference/hf_greedy.py \
  models/Qwen3-0.6B-bf16.safetensors models/Qwen3-0.6B-config.json \
  tools/llama.cpp/tokens/Qwen3-0.6B-Q8_0-17.txt tools/reference/greedy/Qwen3-0.6B.txt
```

The smallest margin is 0.055, so there is no near-tie and all 64 tokens have to be
equal. For a prompt with a margin below 1e-2 the test accepts the other token
of the tie, and goes on with the reference's token.

The prompt was written for this project. The continuation was made by
[Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), which is licensed under
Apache-2.0 ([MODELS.md](../../MODELS.md)).

## The generated Qwen3 model

[`tiny-qwen3/tiny_qwen3.rs`](tiny-qwen3/tiny_qwen3.rs) turns the
[generated `llama` model](../tiny-model/README.md) into a tied `qwen3` one, with
the same shapes and with weights from the same file. No real model is in it.
[`tiny-qwen3/reference/`](tiny-qwen3/reference) has what `transformers` computes
with it at 1 and 17 positions: Q and K after the QK-norm and after RoPE,
`kqv_out`, `l_out`, `result_norm` and the logits.

[`qwen3_tests.rs`](../../crates/model/src/qwen3_tests.rs) compares every position
of these with Scribe in the ordinary test run. The largest NMSE is 1.9e-13. It
also requires that the wrong RoPE pairing and the wrong KV head fail, and at which
tensor and position. After a change to the generator, write both again:

```sh
cargo run --locked -p model --example tiny-qwen3 -- models/scribe-tiny-qwen3-f32.gguf
/tmp/scribe-hf/bin/python tools/reference/tiny_dump.py \
  models/scribe-tiny-qwen3-f32.gguf tools/reference/tiny-qwen3/reference \
  tools/tiny-model/reference/1/tokens.txt tools/tiny-model/reference/17/tokens.txt
```

## Changing a version

Edit `requirements.txt`, run the command again and repeat the comparison with
llama.cpp on the F32 GGUF. `scribe-dump` needs `-nr -ctk f32 -ctv f32 -fa off`.
A new version is a new reference for any profile. Write the greedy tokens and the
dumps of the generated model again too.
