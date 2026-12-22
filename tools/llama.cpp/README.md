# llama.cpp reference dumps

Rung 5 of the verification ladder (#21) compares Scribe against llama.cpp on
the same GGUF file. This directory builds llama.cpp at a pinned commit, CPU
only. It writes full activation and logit dumps for fixed token ids, and it
records llama.cpp's own KL-divergence numbers. The `bench` crate reads the
dumps and compares them.

## One command

```sh
cargo xtask models fetch          # stories15M-q8_0 and Qwen3-0.6B-Q8_0, among others
tools/llama.cpp/run.sh
```

`run.sh` needs `git`, `cmake` and a C++17 compiler. On the first run it fetches
llama.cpp at the commit in [`PIN`](PIN) (`b11576`) into `src/` and builds it
into `build/`; both are gitignored. It then writes, for each model and for
`LENGTHS` (default `1 17 128`):

```text
models/reference/llama.cpp/<model>/<len>/
  index.tsv       one line per tensor: name, ggml type, ne0,ne1,ne2,ne3, file
  <name>.f32      raw little-endian f32, ggml order (ne0 fastest)
  logits.f32      all positions: ne0 = n_vocab, ne1 = n_tokens
  tokens.txt      the token ids that were run
  BUILD_INFO      llama.cpp tag, commit, cmake flags, compiler, host, model SHA-256, threads,
                  llama.cpp args (-nr) and llama.cpp's system_info line (the CPU features it used)
  SHA256SUMS
models/reference/llama.cpp/<model>/kld/
  base.kld, base.log, self.log, BUILD_INFO   llama-perplexity --kl-divergence-base / --kl-divergence on text.txt
```

`tools/llama.cpp/run.sh scribe-tiny-f32` dumps the
[generated test model](../tiny-model/README.md), which you write first. For
this model `run.sh` adds `-ctk f32 -ctv f32 -fa off` and skips the
`llama-perplexity` step, because the model has no tokenizer.

`SCRIBE_MODELS` moves the whole tree, as it does for the model tests. Pass
model stems to dump only some models, for example `tools/llama.cpp/run.sh stories15M-q8_0`.
`THREADS` sets the thread count, which defaults to all cores. The dumps do
not depend on it (see below).

On an 8-core x86-64 box, a run from an empty `src/` and `build/` took 105 s,
including the fetch and the build. With the build already in place, it took 16 s. The dumps take about
590 MB, most of it the 128-token Qwen3 dump.

## What is dumped

`scribe-dump` ([`scribe_dump.cpp`](scribe_dump.cpp)) loads the model with
llama.cpp and decodes the token ids as one teacher-forced batch, with every
position marked as an output. It writes every tensor whose name matches
`--filter`. By default those are the llama.cpp graph names `attn_norm`,
`Qcur`, `Kcur`, `Vcur`, `Qcur_normed`, `Kcur_normed`, `kqv_out`, `attn_out`,
`ffn_inp`, `ffn_norm`, `ffn_gate`, `ffn_up`, `ffn_swiglu`, `ffn_out` and
`l_out`, each with `-<layer>`, plus `result_norm` and `result_output`. Names
that a model's graph does not produce are absent: Qwen3 has 394 tensors and
stories15M 80. llama.cpp gives some names to two nodes; `attn_norm-N`, for
example, names the normalised input and then its product with the weight.
The last node with a name is the one kept. The tool refuses to run if the
batch would be split, so every tensor covers all positions.

The token ids in [`tokens/`](tokens) are the first 1, 17 and 128 ids that each
model's tokenizer gives for [`text.txt`](text.txt), from
`build/bin/llama-tokenize -m <model> -f text.txt --ids`. They are committed so
that Scribe runs exactly the same ids.

## Comparing

```sh
cargo run --release -p bench --bin compare -- REF_DIR TEST_DIR [--max-kld X] [--max-max-kld X] [--min-same-top PCT]
cargo run --release -p bench --bin compare -- REF_DIR - --perturb 1e-3 --max-kld 0   # must FAIL
```

`compare` prints the max absolute difference, the NMSE and the `check-nmse.py`
band for every tensor. For `logits` it prints mean and max KLD (`KL(P_ref ||
P_test)` per position, as `llama-perplexity` defines it) and the same-top-token
percentage. `--max-kld` bounds the mean and `--max-max-kld` the worst
position. It exits 1 on a tensor in the bad band (NMSE >= 1e-2), on a
reference tensor or logits missing from the test dump, on an empty reference,
on a NaN or infinite value in a compared tensor, or on a broken bound. It also
exits 1 when an `index.tsv` has an empty or repeated name, a shape with a zero
dimension or a size that overflows, or `logits` that are not
`n_vocab,n_tokens,1,1` with at least two tokens in the vocabulary, and when a
file does not have the size of its shape. An index error names the line and,
when the line has one, the tensor. An error in a tensor's file names the
tensor. A KLD bound must be finite and at least 0, PCT must be from 0 to 100,
and REL must be finite; anything else is a usage error and exits 2. A dump
without `logits` can be compared as long as no bound is given. Same-top
counts positions whose arg-max token agrees, and a near-tie between the top
two logits can flip under tiny noise, so between different implementations
bound it below 100%. `--perturb REL` compares the reference with a deterministically
perturbed copy of itself. That is the self-test that shows the check can fail.

Measured on b11576, linux x86-64 (AVX2 build, `-nr`), 8 threads, 17 tokens:

| Check | stories15M-q8_0 | Qwen3-0.6B-Q8_0 |
|---|---|---|
| `compare` dump vs itself | mean KLD 0, same top 100% | mean KLD 0, same top 100% |
| `compare --perturb 1e-3` | mean KLD 2.2e-5, NMSE 1.0e-6 | mean KLD 8.3e-5, NMSE 1.0e-6 |
| `llama-perplexity` self KLD on `text.txt` (`kld/self.log`) | 0.000000 ± 0.000001 | 0.000001 ± 0.000001 |

The self KLD is float noise around 0, not exactly 0 (max per token about
5e-5), so `verify.sh reference` accepts a mean within 1e-5 of 0.
| two `run.sh` runs, 8 threads | identical `SHA256SUMS` | identical `SHA256SUMS` |

For scale, llama.cpp's README reports BF16 vs FP16 at mean KLD 2.5e-5, and
Q8_0 vs f16 at about 1.4e-3 with 97.7% same top token.

## Gotchas

- **Weight repacking makes runs differ.** On a CPU with AMX and a
  `GGML_NATIVE` build, llama.cpp repacks Q8_0 weights into an AMX buffer.
  Two 8-thread runs of Qwen3-0.6B-Q8_0 at 128 tokens of a `GGML_NATIVE=ON`
  build (AVX-512 + AMX_INT8, `REPACK = 1`) differed by mean KLD 5.6e-3
  (max 0.046, same top 97.7%); across 7 pairs of 5 such runs it ranged
  3.9e-3 to 9.9e-3, and with `-nr` the same build was bit-identical,
  and results depended on the CPU. So `run.sh`
  passes `-nr` (`--no-repack`) to `scribe-dump` and `llama-perplexity`, and
  on x86-64 `build.sh` turns `GGML_NATIVE` off and pins AVX2/FMA/F16C/BMI2,
  with AVX-512 and AMX off. With that, repeated 8-thread runs are
  bit-identical, and `-nr` makes no difference to the AVX2 build. The
  `system_info` line in `BUILD_INFO` shows which CPU features were used.
- **Attention rounds K and V to F16 by default.** llama.cpp stores the KV cache
  as F16, and with flash attention it also casts K and V to F16 when the cache
  is F32. On the generated F32 model that alone gives an NMSE of up to 1.6e-6
  at 17 tokens. With `-ctk f32 -ctv f32 -fa off` the largest is 1.0e-12. The
  Qwen3 and stories15M dumps keep the defaults.
- **Dumps are tied to the ISA.** The kernels' summation order follows the ISA.
  On the same box, a native (AVX-512, `-nr`) Qwen3 dump differs from the
  AVX2 one by mean KLD 1.5e-3. Compare dumps from the same `cmake_flags`,
  and expect non-x86 builds (which keep `GGML_NATIVE`) to differ.
- `llama-perplexity` prints its KLD to 6 decimals. Its self KLD is 0.000000
  for stories15M and 0.000001 for Qwen3. The exact zero check is `compare`
  on the f32 dumps.
- llama.cpp gives some names to two graph nodes: `attn_norm-N` is first the
  normalised input and then its product with the norm weight. `scribe-dump`
  keeps the last node computed under a name, which is the tensor the name
  stands for (here the weighted one), and creates its `--out` directory.
- `--kl-divergence` needs at least `2 * n_ctx` tokens, so `run.sh` uses
  `-c 128` on the roughly 500-token `text.txt`.
- If `SOURCE_DATE_EPOCH` is set, llama.cpp turns `GGML_NATIVE` off.
  `build.sh` warns about it.
- The dump format is plain TSV, not JSON, because only `server` may depend
  on `serde_json`. #20's Hugging Face dumps should write the same `index.tsv`
  so that the same comparator reads both.
