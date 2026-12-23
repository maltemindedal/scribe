# 0006: Fix the summation order of Q8_0 products

- **Status:** Accepted. The scalar kernels follow it since #24, and no others
  exist yet. Rule 1 is final for NEON. It is not final
  for AVX2, where its cost has not been measured.
- **Source:** [issue #100](https://github.com/maltemindedal/scribe/issues/100).
  The maintainer decided this on 2026-12-22.

## Context

The Q8_0 path will round activations to 8-bit integers before each matrix
product. A difference in the last bit of an earlier sum then either
disappears in the rounding or moves a value by a whole step. Issues #30 and
#31 first asked for scalar and SIMD logits within 1e-5. That does not fit such
a path: a correct SIMD kernel can fail it, and a bound loose enough to pass
would also let real errors through.

SIMD kernels usually keep several partial sums per row, so their result
depends on the instruction set and on how many rows they compute at once.
Issue #34 first tested 1, 2, 4 and 8 threads, which cannot show the second
effect. Those counts split every matrix of a Qwen3-0.6B layer into multiples
of four rows.

The criteria of these issues were updated on 2026-12-22 and follow the rules
below.

## Decision

[Numerics](../../numerics.md#q8_0-rules) states the rules in full:

1. Identical inputs give identical bits, in every kernel, row position and
   thread count. The sum of a row has one fixed order.
2. Rows are split over threads in multiples of four.
3. End-to-end scalar against SIMD on Q8_0 uses calibrated NMSE and KLD bounds.
4. The 1e-5 bound stays for paths with `f32` activations.
5. `algebraic_*` operations are not used in anything rule 1 covers.

The issue left the step open: fused or unfused. It is unfused, a rounded
product and then a rounded sum. The scalar kernel has to give the same bits,
and a target without fused multiply-add computes it in a library function.
Baseline x86-64 is such a target.

The quantiser multiplies by the reciprocal `1 / d`, as ggml does. It does not
divide by `d`, although the recipe in
[#24](https://github.com/maltemindedal/scribe/issues/24) writes
`round(x / d)`. That wording has to follow this record. The two gave different
integers for 17 of 6.4 million random values, so a kernel that divides fails
rule 1.

## Evidence

**Run for the issue**, on arm64 macOS with the kernels in
[`research/qk_verified_crate`](../../../research/README.md). The network was
synthetic: 28 feed-forward layers with Qwen3's widths, random weights, no
attention and 12 seeds. The figures are relative rms differences in the final
state.

| Experiment | Result |
|---|---|
| Scalar against the one-row and four-row NEON kernels, Q8_0 activations | 17 of 24 runs from 1.1e-3 to 2.4e-2, the other 7 near 3e-7 |
| Scalar only, last bit flipped in half of the SwiGLU outputs | 9 of 12 identical, 3 from 1.1e-2 to 2.6e-2 |
| The same flips with `f32` activations | 3.1e-6 to 3.5e-6 in all 12 |
| Scalar against NEON with the order and step of rule 1 | Identical bits in all 12 |

**Run for this record**, on the machine below with random blocks and fixed
seeds:

- NEON kernels that follow rule 1, one with one row per call and one with
  four, gave the scalar kernel's bits in 20,000 cases of four rows and 0 to 99
  blocks. They also did with weights of -128 and with zero, negative,
  subnormal, infinite and NaN scales, counting any NaN as equal to any other.
- Kernels that break the rule were visible. Of 1,000 rows of 32 blocks, this
  many had other bits than the scalar kernel:

| Kernel | Rows that differ |
|---|---|
| Research, one row per call: partial sums and a fused step | 809 |
| Research, four rows per call: partial sums and a fused step | 798 |
| Scalar with a fused step | 523 |
| Scalar with `algebraic_add` and `algebraic_mul` | 523 |
| Scalar with the blocks in reverse order | 801 |

**Read:** the [llama.cpp reference notes](../../../tools/llama.cpp/README.md)
record the same effect on real weights. AVX-512 and AVX2 dumps of Qwen3-0.6B
differ by a mean KLD of 1.5e-3, because the summation order follows the
instruction set.

**Not verified:** the size of the effect in Scribe on real Qwen3 weights, and
anything on x86-64.

## Cost on NEON

One thread, in microseconds per matrix-vector product. "Research" is the
kernel in `research/qk_verified_crate` as it is. "Ordered" follows rule 1.
Times are medians. The change is the median of the ratios between the two in
the same round, with its quartiles.

| Weights | Rows per call | Research | Ordered | Change |
|---|---|---|---|---|
| K or V, 1024 x 1024 | 4 | 13.8 | 14.0 | +1.7% (+0.4 to +3.0) |
| Q, 2048 x 1024 | 4 | 29.9 | 30.2 | +1.0% (-0.8 to +2.5) |
| Output, 1024 x 2048 | 4 | 30.4 | 31.2 | +3.2% (+1.3 to +4.3) |
| Gate or up, 3072 x 1024 | 4 | 45.8 | 46.8 | +2.0% (+0.6 to +4.2) |
| Down, 1024 x 3072 | 4 | 42.4 | 43.0 | +1.2% (-0.3 to +2.7) |
| All of these for 28 layers, from memory | 4 | 7,146 | 7,351 | +2.1% (-0.2 to +4.5) |
| K or V, 1024 x 1024 | 1 | 17.0 | 17.6 | +3.1% (+2.0 to +3.9) |
| Q, 2048 x 1024 | 1 | 34.3 | 35.4 | +3.4% (+2.0 to +5.0) |
| Output, 1024 x 2048 | 1 | 33.9 | 35.2 | +3.7% (+2.6 to +4.9) |
| Gate or up, 3072 x 1024 | 1 | 52.1 | 53.3 | +2.3% (+0.9 to +3.6) |
| Down, 1024 x 3072 | 1 | 51.3 | 54.3 | +5.6% (+4.5 to +7.2) |
| All of these for 28 layers, from memory | 1 | 7,539 | 7,717 | +2.5% (+0.9 to +4.3) |

With four rows per call, which is how rule 2 computes all but the last rows of
a matrix, the fixed order costs 1.0 to 3.2% on single matrices and 2.1% when
the weights come from memory. The decision was to be reopened if the cost were
too high. This cost is small, so rule 1 is final for NEON.

- **Machine:** MacBook Pro (`Mac17,8`), Apple M5 Pro, 24 GiB, on mains power,
  macOS 27.3 (26C62). Measured on 2026-12-22 with a program built by rustc
  1.100.1 at `opt-level` 3 with fat LTO.
- **Runs:** two sets of three processes, one straight after the other, 40
  rounds per process and 20 for the last row of each half. A round times
  every kernel once, in an order that shifts each round. No median change
  differs by more than 1.1 points between the two sets.
- **Conditions:** no build or test was running before, during or after.
  Endpoint protection software was active, and other programs used some CPU.
  It was 96% idle before, 94% between the sets and 79% after. During the runs,
  one-second samples had a median of 89% and a minimum of 35%. The benchmark
  itself takes about 6%.
- **Shapes:** rows by columns, as `scribe info` prints them for the pinned
  [Qwen3-0.6B-Q8_0](../../../MODELS.md), with the order swapped. The weights are
  random. The output head was not run.
- **Single matrices** are repeated and fit in the 16 MiB L2 cache. The last
  row of each half reads 446 MiB of weights once per kernel and round, so they
  come from memory, as they do when a model generates text.
- **Scale conversion:** the ordered four-row kernel converts the four scales
  of a block together, and the research kernel one at a time. The research
  order with the new conversion ran at -1.9 to +0.8% of the research kernel,
  so the conversion hides at most about 2 points of the cost on a matrix.
- **Fused step:** the same order with a fused step was at most 0.3 points
  faster with four rows per call. With one row per call it was up to 2 points
  faster at 1024 columns, and 8 and 13 points slower at 2048 and 3072.
- **Agreement:** every row of the ordered kernels had the scalar kernel's
  bits, on every shape.
- **Not explained:** with one row per call, 1024 x 2048 cost 3.6 to 4.0% in
  the six processes. In earlier runs, which are not used because builds were running,
  it cost about 17% in three of four processes. With four rows per call no
  earlier run was above 3.4%.

The program is not in the repository. The numbers describe one machine. They
are a record, not a target: CI does not measure speed
([ADR 0002](0002-correctness-only-ci.md)).

## Test plan

Rule 1 hides a broken rule 2: when every kernel gives the same bits, an uneven
split changes nothing. So the two rules need separate tests, and the thread
test needs a kernel that breaks rule 1 as its control.

| Test | Has to fail for |
|---|---|
| One-row and four-row kernels against the scalar kernel, by bits | A kernel with partial sums, a fused step or another block order |
| SIMD quantisers against the scalar quantiser, integers and stored scale, by bits, on exact ties and on values where `v * id` and `v / d` round differently | Ties rounded away from zero, or a division by `d` |
| The partition function: bands cover every row once, and each starts at a multiple of four | Rows divided evenly over the threads |
| Matrix product at 1 to 8 threads against 1 thread, by bits | A kernel with partial sums on rows divided evenly |

All four were run in a prototype and failed for the cases they name. The
quantiser test needs chosen values, because random ones almost never tell the
recipes apart. Its prototype compared the integers, not the stored scale. The partition test rejected an even split of 1024 and 2048 rows
at 3, 5, 6 and 7 threads, and of 3072 rows at 5 and 7.

The thread test gives these numbers of rows that differ from one thread, with
the research kernels, four rows per call and one-row calls for the rest of a
band:

| Weights | Split | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| 1024 x 1024 | Even | 0 | 4 | 0 | 4 | 9 | 12 | 0 |
| 2048 x 1024 | Even | 0 | 5 | 0 | 6 | 7 | 3 | 0 |
| 1024 x 2048 | Even | 0 | 2 | 0 | 3 | 13 | 11 | 0 |
| 3072 x 1024 | Even | 0 | 0 | 0 | 9 | 0 | 13 | 0 |
| 1024 x 3072 | Even | 0 | 4 | 0 | 4 | 15 | 14 | 0 |
| All five, and 1023, 1026 and 3 rows | Multiples of four | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

- Counts of 2, 4 and 8 see nothing on these shapes, so the test needs 3, 5, 6
  and 7.
- 3072 rows also split into multiples of four at 3 and 6 threads, so the
  control needs a matrix with 1024 or 2048 rows.
- The kernels that follow rule 1 gave 0 everywhere, with either split.
- The multiples-of-four row is also 0 for kernels that break rule 1, so a
  green thread test does not show that rule 1 holds.

[#24](https://github.com/maltemindedal/scribe/issues/24),
[#30](https://github.com/maltemindedal/scribe/issues/30) and
[#31](https://github.com/maltemindedal/scribe/issues/31) own the kernel and
quantiser tests, [#33](https://github.com/maltemindedal/scribe/issues/33) the
partition test and [#34](https://github.com/maltemindedal/scribe/issues/34) the
thread test.

## Consequences

- The scalar kernels of #24 are the first with this order. The NaN, infinite,
  tiny and huge inputs that this record left open are decided in
  [numerics](../../numerics.md#q8_0-rules).
- A kernel test needs no tolerance. A SIMD kernel is right when its bits equal
  the scalar kernel's.
- A kernel cannot keep partial sums of one row to hide the latency of the
  additions. It can compute several rows at once.
- Scribe's Q8_0 sums follow the order of llama.cpp's portable C kernel, not of
  its SIMD kernels, so comparisons with llama.cpp still need bounds.
- [#31](https://github.com/maltemindedal/scribe/issues/31) measures the cost on
  AVX2 before it writes the kernel. If that shows that rule 1 is too expensive
  there, the maintainer reopens this decision here.
