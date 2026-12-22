# Numerics

The precision each value has in the forward pass, and what the scalar
operations in [`kernels::scalar`](../crates/kernels/src/scalar.rs) promise
about their results. The rules for Q8_0 are decided, but not built.

## Precision policy

| Value | Precision |
|---|---|
| Activations, norms, softmax, logits | `f32` |
| Accumulators | `f32`, except the sum of squares in RMSNorm |
| Weights | Quantised blocks. Today the forward pass decodes every weight to `f32` while loading. That is exact for F16, BF16 and Q8_0: the product of an 8-bit integer and an F16 scale fits in an `f32`. |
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

An `f32` reduction keeps 16 running values, adds them in order at the end, and
then adds the elements left over. The code fixes this order, so a sum has the
same bits on every target and at every optimisation level, and the compiler
can still use vector registers. Q8_0 products have [another order](#q8_0-rules).

The `algebraic_*` operations let the compiler choose the order. No crate in the
workspace uses them.

## Q8_0 rules

These rules are decided, not built. No crate computes a matrix product with
Q8_0 weights yet.
[ADR 0006](architecture/decisions/0006-q8-0-summation-order.md) has the
reasons, the measured cost and the test plan.

### 1. Identical inputs give identical bits

This covers the activation quantiser and the matrix-vector product. The scalar
kernel, every SIMD kernel, one-row and four-row calls, and every thread count
give the same bits.

One row of the product adds one term per block, first block first. `w` is the
weight row and `x` the quantised activation:

```text
sum = +0.0
for each block b, in order:
    i     = sum over j of w[b].qs[j] * x[b].qs[j]    exact, in i32
    scale = f32(w[b].d) * f32(x[b].d)                exact for finite scales
    term  = f32(i) * scale                           rounded to f32
    sum   = sum + term                               rounded to f32
```

- `i` can be added up in any order. It is at most 32 * 128 * 127 = 520,192, so
  its conversion to `f32` is exact too.
- The step is unfused. `mul_add`, `vfmaq_f32` and `_mm256_fmadd_ps` round once
  where the rule rounds twice.
- A SIMD kernel may hold the sums of several rows in one register, one row per
  lane. It may not split the sum of one row into partial sums.
- The sum starts at +0.0, not at the first term. This decides the sign of a
  zero result.
- When a result is NaN, every kernel gives NaN. Its sign and payload are not
  covered.

The quantiser takes 32 values at a time. Every operation rounds to `f32`:

```text
amax = largest |v| in the block
d    = amax / 127
id   = 1 / d, or 0 when d is 0
q    = v * id, rounded to an integer with ties to even, clamped to [-127, 127]
```

`id` comes from the `f32` value of `d`. The block then stores `d` through
[`f32_to_f16`](#16-bit-floats).

This is ggml's recipe with two changes: ggml's scalar quantiser rounds ties
away from zero, and ggml does not clamp. The rule is `v * id`, not `v / d`,
because the two can round to different integers.

Three inputs are not decided: NaN or infinity, an `amax` so small that `1 / d`
overflows, and an `amax` from about 8.3e6 up, where `d` becomes infinity as
`f16`. [#24](https://github.com/maltemindedal/scribe/issues/24) has to define
them, and the SIMD quantisers have to match.

### 2. Rows are split in multiples of four

Every thread's band starts at a multiple of four rows, and the last band takes
the remainder. A band can be empty. One split that does this, in integer
arithmetic:

```text
start(t) = 4 * (t * (rows / 4) / threads)    for t in 0..threads
end(t)   = start(t + 1), or rows for the last band
```

Inside a band the four-row kernel runs from the start, and the one-row kernel
takes what is left. Only the last band has rows left, so a row gets the same
kernel at every thread count. Tests include 3, 5, 6 and 7 threads.

### 3. End-to-end comparisons on Q8_0 use calibrated bounds

| Comparison | Requirement |
|---|---|
| Quantiser or matrix-vector product, any two kernels, same input | Identical bits |
| Whole model, same kernels, at another thread count or with another split of the tokens | Identical bits |
| Whole model, scalar against SIMD | NMSE and KLD bounds |

The last row needs bounds because rule 1 does not cover the `f32` operations.
A SIMD `expf` or norm may differ from the scalar one in the last bits, and the
quantiser can turn that into a whole step. The bounds come from a versioned
[acceptance profile](../tools/llama.cpp/README.md#accepting). There is no Q8_0
profile yet.

### 4. The 1e-5 bound is for `f32` activations

Scalar and SIMD logits have to agree within a relative 1e-5 on a path that never
quantises activations. The bound does not apply to a Q8_0 path.

### 5. No `algebraic_*` operations under rule 1

The quantiser and the matrix-vector product do not use `algebraic_*`
operations, in scalar code or in SIMD code. They let the compiler choose the
order and fuse the step.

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
