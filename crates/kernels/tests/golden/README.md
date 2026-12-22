# Dequantiser fixtures

gguf-py's decoded values for a few blocks of each type, which
[`golden.rs`](../golden.rs) compares with `kernels::scalar::dequantize_row`.
[`tools/dequant_goldens.py`](../../../../tools/dequant_goldens.py) writes every
file here except this one. From the repository root, with the packages in
[`tools/requirements-gguf.txt`](../../../../tools/requirements-gguf.txt)
installed and the three models in `models/`:

```sh
python3 tools/dequant_goldens.py models/Qwen3-0.6B-Q8_0.gguf models/SmolLM2-135M-Instruct-Q8_0.gguf models/qwen2.5-0.5b-instruct-q4_k_m.gguf
```

The output is the same on every run. The committed files were written with
gguf 0.19.0 and numpy 2.5.5.

| File | Content |
|---|---|
| `<source>.<type>.blocks` | Raw blocks |
| `<source>.<type>.f32` | Their values as little-endian `f32`. A computed NaN is stored as `0x7fc00000`. |
| `f16_to_f32.fnv1a64` | FNV-1a hash of numpy's result for all 65,536 patterns, with every NaN quiet |
| `f32_to_f16.fnv1a64` | The same for each `f32` whose low 12 bits are `0`, `1` or `0xfff`, with every NaN as `0x7e00` |

`synthetic` blocks are seeded noise. For the quantised types the scale, and
the minimum if there is one, is also set to zero, negative, subnormal, the
largest finite value, infinity and NaN. One block is all ones, and another is
all ones except for a finite scale and minimum. Q8_K is missing because gguf-py cannot read it.

## Samples from models

The other sources hold three blocks from each of three tensors of every
quantised type in a pinned model. [`MODELS.md`](../../../../MODELS.md) has the
licences, and [`crates/xtask/models.toml`](../../../xtask/models.toml) the
pinned revisions.

| Source | Tensors | Licence |
|---|---|---|
| `Qwen3-0.6B-Q8_0` ([Qwen/Qwen3-0.6B-GGUF](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF)) | `token_embd.weight`, `blk.13.ffn_up.weight`, `blk.27.ffn_up.weight` | Apache-2.0 |
| `SmolLM2-135M-Instruct-Q8_0` ([bartowski/SmolLM2-135M-Instruct-GGUF](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF)) | `token_embd.weight`, `blk.21.attn_v.weight`, `blk.9.attn_v.weight` | Apache-2.0 |
| `qwen2.5-0.5b-instruct-q4_k_m` ([Qwen/Qwen2.5-0.5B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF)) | Q4_K: `blk.11.ffn_down.weight`, `blk.2.ffn_down.weight`, `blk.5.ffn_down.weight`<br>Q5_0: `token_embd.weight`, `blk.19.attn_q.weight`, `blk.9.attn_q.weight`<br>Q6_K: `blk.0.ffn_down.weight`, `blk.21.ffn_down.weight`, `blk.9.ffn_down.weight`<br>Q8_0: `output.weight`, `blk.19.attn_v.weight`, `blk.9.attn_v.weight` | Apache-2.0 |

`cargo xtask models fetch` gets the Qwen2.5 file only with `--set all`. `real`
in `golden.rs` names each of these fixtures, so a lost one fails the test.

The generator checks each model against
[`crates/xtask/models.toml`](../../../xtask/models.toml), and writes samples
into the repository only from an Apache-2.0 model. For any other pinned model,
or for a longer run, write elsewhere and point the test there:

```sh
python3 tools/dequant_goldens.py --out /tmp/goldens --blocks 5000 models/stories15M-q8_0.gguf
SCRIBE_DEQUANT_GOLDENS=/tmp/goldens cargo test --locked -p kernels --test golden
```
