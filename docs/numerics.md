# Numerics

The precision each value has in the forward pass, and what the operations in
[`kernels::scalar`](../crates/kernels/src/scalar.rs) and their SIMD versions
promise about their results.

## Precision policy

| Value | Precision |
|---|---|
| Activations, norms, softmax, logits | `f32` |
| Accumulators | `f32`, except the sum of squares in RMSNorm |
| Weights | Q8_0 matrices stay in their blocks. F16 and BF16 matrices are decoded to `f32` while loading, which is exact. |
| Activations in a Q8_0 matrix product | Q8_0, quantised once for all the matrices they are applied to: Q, K and V share one, and so do gate and up. |
| KV cache | `f32`: K after RoPE, and V. |
| Attention scores | `f32`, one at a time. No row of them is held ([order](#attention)). |

`f64` appears in three places:

- **RMSNorm** squares each element in `f32` and adds the squares in `f64`, as
  ggml does. `eps` is added to the mean inside the square root.
- **RoPE frequencies** are computed in `f64`, including the optional division
  by `rope_freqs.weight`, and rounded to `f32` once. The rounding error of a
  frequency is multiplied by the position, so a table built in `f32` drifts at
  long contexts.
- **RoPE angles** are `position * frequency` in `f64`. Their sine and cosine
  are rounded to `f32`. A layer computes them once per position, for all its heads,
  in scalar code on every CPU.

## Summation order

An `f32` reduction keeps 16 running values, adds them in order at the end, and
then adds the elements left over. The code fixes this order, so a sum has the
same bits on every target and at every optimisation level, and the compiler
can still use vector registers. Q8_0 products have [another order](#q8_0-rules).

The `algebraic_*` operations let the compiler choose the order. No crate in the
workspace uses them.

## Attention

`kernels::attention::attend` computes the softmax of a query head while it reads
the keys and values of its KV head, first position first. `m` is the largest score
so far, and it starts at `-inf`:

```text
for each position p, in order:
    s = dot(query, key[p]) * factor
    if s is -inf: skip p
    if s > m:                    # a new maximum
        keep = expf(m - s)
        sum, out = sum * keep, out * keep
        m = s
    weight = expf(s - m)
    sum = sum + weight
    out = out + weight * value[p]
out = out / sum
```

- The result depends only on the positions up to the query, in their order. So a
  prompt in one chunk, in several, or token by token gives the same bits, in `f32`
  as well as in Q8_0. This holds as long as every kernel gives a row the same bits
  whatever the number of rows.
- The dot products and the additions to `out` use the [SIMD kernels](#simd-kernels).
  A step that handles one value at a time, `expf`, is scalar code on every CPU, and
  so are the scaling of `out` and the last division. The bits are the same with
  every table.
- A softmax of the whole row adds in another order. Over 81 positions of the
  generated models the logits differ from that by at most 1.2e-5, and the tests
  allow a relative 1e-5, or an absolute 1e-5 for a logit below 1.
- `softmax` has the same special cases, but the pass does not use it.

## SIMD kernels

[`Kernels`](../crates/kernels/src/dispatch.rs) is a table with one function per
vector operation. The first use picks the table for the CPU, and
[`SCRIBE_FORCE_SCALAR`](reference/configuration.md#scribe_force_scalar) can ask
for the scalar one.

| Table | Used when the CPU has |
|---|---|
| `neon` | NEON, on arm64 |
| `avx2` | AVX2, FMA and F16C, all three, on x86-64 |
| `scalar` | Anything else, and every other architecture |

The tables hold `expf` and SiLU over a slice, softmax, SwiGLU, RMSNorm, RoPE
with both pairings, AXPY, the dot products of `f32` with `f32` and with `f16`,
and the `f32` matrix product. The Q8_0 kernels are scalar on every CPU.

The pass uses all of them except softmax, which [attention](#attention) replaces,
`expf` and SiLU over a slice, and the product with `f16`.

**Every table gives the same bits for the same input.** Only the sign and payload
of a NaN can differ. So the bound between two kernels is 0 ulp, and the tables
below hold for all of them. A SIMD kernel gets there like this:

- It keeps the same 16 running values, in four or two registers, and adds them
  with the same scalar code in the same order.
- Its multiply-and-add step rounds twice, as the scalar one does. `expf` is
  fused in both. In a test on an M-series Mac, a fused dot product was at most
  1 ns faster at 128 elements, no faster at 1024, and slower at 3072.
- The elements left over after the last full register go through the scalar
  function. llama.cpp calls the C library there.

## Q8_0 rules

The scalar kernels `quantize_row_q8_0`, `vec_dot_q8_0_q8_0` and `matvec_q8_0`
follow rule 1. There are no SIMD kernels for Q8_0 or threads yet, so the parts
about them are decided, not built.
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

This is the recipe of ggml's scalar and NEON quantisers with two changes: the
scalar one rounds ties away from zero, and neither clamps. The rule is `v * id`,
not `v / d`, because the two can round to different integers. ggml's AVX2
quantiser takes `id` as `127 / amax`, which can also give other integers.

Some blocks have no usable `f16` scale. Every quantiser has to treat them like
this:

| Block | Result | ggml, scalar and NEON |
|---|---|---|
| All zeros, or `d` rounds to 0 as `f16` (`amax` up to about 3.8e-6) | `d = 0` and every `q = 0` | Keeps the integers with `d = 0`. The products are the same. |
| `d` rounds to infinity as `f16` (`amax` from about 8.3e6) | `d = NaN` and every `q = 0` | Stores `d = inf`. The products are infinite or NaN. |
| Any value is infinite | `d = NaN` and every `q = 0` | Stores `d = inf` with every `q = 0`, or NaN. The products are NaN. |
| Any value is NaN | `d = NaN` and every `q = 0` | The NEON quantiser stores a NaN scale. The scalar one can miss the NaN. |

So an activation that Q8_0 cannot hold makes every product of its position NaN.
From there NaN spreads to the logits of that position. If a later attention reads
it, it also spreads to every later position. There is no error, and no number that
looks valid. The first row covers every block in which `1 / d` would overflow.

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

The last row allows bounds because rule 1 does not cover the `f32` operations.
A SIMD `expf` or norm that differs from the scalar one in the last bits can make
the quantiser move by a whole step. The bounds would come from a versioned
[acceptance profile](../tools/llama.cpp/README.md#accepting). For scalar against
llama.cpp, see [Q8_0 against llama.cpp](../tools/llama.cpp/README.md#q8_0-against-llamacpp).

There is no profile for scalar against SIMD, because the [SIMD kernels](#simd-kernels)
of today meet a stricter requirement: the whole model gives identical bits. A
kernel that gives up equal bits for an `f32` operation needs a profile first.

### 4. The 1e-5 bound is for `f32` activations

Scalar and SIMD logits have to agree within a relative 1e-5 on a path that never
quantises activations. The bound does not apply to a Q8_0 path. Today they are
equal on both.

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
| `attend` | a score is `-inf` | that position adds nothing |
| `attend` | every score is `-inf`, or there is no position | 0 for every element |
| `attend` | any score is NaN or `+inf` | NaN for every element |
| `silu` | `-inf` | NaN, as in ggml |
| `quantize_row_q8_0` | a block with NaN, an infinity or an element above about 8.3e6 in magnitude | NaN in every product with that block |
| `rms_norm` | an element above about 1.8e19 in magnitude | 0 for every finite element, as in ggml: its `f32` square is `inf` |

NaN in the input of any other operation reaches every output that depends on
it. A fully masked softmax row is 0 rather than NaN because `-inf - -inf` is
NaN. The outputs of such a row sum to 0, not 1.

## Tests

The unit tests in `scalar.rs` compare each `f32` operation with a direct `f64`
version on lengths 1, 7, 31, 33, 127, 128, 129 and 1000. The bound is a
relative error of 1e-6. For sums it is relative to the sum of the magnitudes,
because terms that cancel make the result itself arbitrarily small.

The unit tests in [`q8_0.rs`](../crates/kernels/src/q8_0.rs) check the bits of the
Q8_0 kernels against rule 1, and the product against an `f64` product of the
decoded blocks. In `model`, they check that each matrix gets its own activation
and that an activation is quantised once.

[`simd.rs`](../crates/kernels/tests/simd.rs) compares the SIMD kernels of the CPU
with the scalar ones by their bits: every length from 0 to 70, 127 to 129, 1000,
1024 and 3072, at four alignments, special values at every position, and a sample
of the whole range for `expf` and SiLU. It fails on a CPU that has no SIMD table,
so a run in CI cannot compare the scalar kernels with themselves. `verify.sh test`
prints which table was compared.
[`codegen.rs`](../crates/kernels/tests/codegen.rs) builds the crate with
optimisation and reads the assembly: no SIMD kernel may call an intrinsic, a helper
or the C library's `fma`. In `model`, the generated models run with both tables:
every activation and logit has the same bits, and with either table every way to
split a prompt gives the bits of a scalar pass without a cache.
