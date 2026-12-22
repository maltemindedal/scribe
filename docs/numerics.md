# Numerics

The precision each value has in the forward pass, and what the scalar
operations in [`kernels::scalar`](../crates/kernels/src/scalar.rs) promise
about their results.

## Precision policy

| Value | Precision |
|---|---|
| Activations, norms, softmax, logits | `f32` |
| Accumulators | `f32`, except the sum of squares in RMSNorm |
| Weights | Quantised blocks. The forward pass reads only F32 weights today. |
| KV cache | `f32` during bring-up. It is not built yet ([roadmap](https://github.com/maltemindedal/scribe/issues/1)). |

`f64` appears in three places:

- **RMSNorm** squares each element in `f32` and adds the squares in `f64`, as
  ggml does. `eps` is added to the mean inside the square root.
- **RoPE frequencies** are computed in `f64`, including the optional division
  by `rope_freqs.weight`, and rounded to `f32` once. The rounding error of a
  frequency is multiplied by the position, so a table built in `f32` drifts at
  long contexts.
- **RoPE angles** are `position * frequency` in `f64`. Their sine and cosine
  are rounded to `f32`.

## Summation order

A reduction keeps 16 running values, adds them in order at the end, and then
adds the elements left over. The code fixes this order, so a sum has the same
bits on every target and at every optimisation level, and the compiler can
still use vector registers.

The `algebraic_*` operations let the compiler choose the order. No crate in the
workspace uses them.

## `expf`

`expf` is a port of ggml's `ggml_v_expf` from the llama.cpp revision in
[`PIN`](../tools/llama.cpp/PIN). Softmax and SiLU use it in place of the
platform's `exp`, so their results do not depend on the C library.

- It returned the same bits as ggml's NEON version on all 2^32 inputs, NaN
  payloads aside. That was measured once on arm64 macOS. The test suite keeps
  28 of those results.
- Its largest error against `f64` over the same inputs was 1.954 ulp. The
  tests sample the range and require at most 2.
- It uses fused multiply-add. A target without that instruction calls a library
  function, which gives the same result more slowly.

Softmax and SiLU can still differ from llama.cpp in the last bits, for two
reasons:

- llama.cpp calls the C library's `expf` for the elements left over after its
  last full vector.
- In softmax, llama.cpp adds the exponentials in `f64` and multiplies by the
  reciprocal of the sum. Scribe adds them in `f32` and divides.

## 16-bit floats

`f16_to_f32` and `bf16_to_f32` are exact for every finite value. `f32_to_f16`
rounds to nearest, with ties to even, and gives infinity from 65520 up.

| Conversion | NaN result |
|---|---|
| `f16_to_f32`, `f32_to_f16` | Quiet, with the sign and the top payload bits kept, as the F16C and NEON instructions do |
| `bf16_to_f32` | The same bits, so a signalling NaN stays signalling |

numpy quiets a signalling f16 only on some machines, so the comparison with it
quiets every NaN first.

`dequantize_row` returns the same bits as gguf-py, with one exception: where
the scale or minimum makes a value NaN, the sign and payload of that NaN
depend on the target.

## Infinity and NaN

| Operation | Input | Result |
|---|---|---|
| `expf` | above 88.72283 | `inf` |
| `expf` | below about -103.97 | 0, after a range of subnormal results |
| `softmax` | an element is `-inf` | 0 for that element |
| `softmax` | every element is `-inf` | 0 for every element |
| `softmax` | no elements | no elements |
| `softmax` | any element is NaN or `+inf` | NaN for every element |
| `silu` | `-inf` | NaN, as in ggml |
| `rms_norm` | an element above about 1.8e19 in magnitude | 0 for every finite element, as in ggml: its `f32` square is `inf` |

NaN in the input of any other operation reaches every output that depends on
it. A fully masked softmax row is 0 rather than NaN because `-inf - -inf` is
NaN. The outputs of such a row sum to 0, not 1.

## Tests

The unit tests in `scalar.rs` compare each `f32` operation with a direct `f64`
version on lengths 1, 7, 31, 33, 127, 128, 129 and 1000. The bound is a
relative error of 1e-6. For sums it is relative to the sum of the magnitudes,
because terms that cancel make the result itself arbitrarily small.
