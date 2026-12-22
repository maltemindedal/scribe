//! Scalar `f32` operations for the forward pass. None of them allocates.
//!
//! Each function asserts that its slices fit together. `zip` would otherwise
//! stop at the shorter one and return a plausible wrong result.
//!
//! Reductions keep 16 running values, which the compiler can put in vector
//! registers. The order of the additions is written out, so a sum does not
//! depend on the target or the optimisation level. `docs/numerics.md` has the
//! precision of each operation.

use crate::BlockQ8_0;
pub use crate::expf::expf;

/// Running values per reduction: four NEON or two AVX2 registers of `f32`.
const LANES: usize = 16;

/// Folds each whole chunk of `x` into one accumulator per lane, joins the
/// lanes in order, then folds in the remaining elements.
fn reduce<T: Copy>(x: &[f32], start: T, step: impl Fn(T, f32) -> T, join: impl Fn(T, T) -> T) -> T {
    let mut lanes = [start; LANES];
    let (chunks, tail) = x.as_chunks::<LANES>();
    for chunk in chunks {
        for (lane, &v) in lanes.iter_mut().zip(chunk) {
            *lane = step(*lane, v);
        }
    }
    let joined = lanes.into_iter().fold(start, join);
    tail.iter().fold(joined, |acc, &v| step(acc, v))
}

/// Which elements of a head RoPE rotates together. The architecture decides
/// this, not the file. A wrong pairing is invisible at position 0, where every
/// angle is zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RopePairing {
    /// Element `2i` with `2i + 1`. llama.cpp's `NORMAL`, used by `llama`.
    Normal,
    /// Element `i` with `i + n / 2`. llama.cpp's `NEOX`.
    Neox,
}

/// `sum(a[i] * b[i])`, accumulated in `f32`.
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "dot: lengths differ");
    let mut lanes = [0.0; LANES];
    let (a, a_tail) = a.as_chunks::<LANES>();
    let (b, b_tail) = b.as_chunks::<LANES>();
    for (a, b) in a.iter().zip(b) {
        for (lane, (a, b)) in lanes.iter_mut().zip(a.iter().zip(b)) {
            *lane += a * b;
        }
    }
    let joined: f32 = lanes.into_iter().sum();
    let tail = a_tail.iter().zip(b_tail);
    tail.fold(joined, |sum, (a, b)| sum + a * b)
}

/// `out[r] = sum(w[r][c] * x[c])`, with each row of `w` contiguous.
pub fn matvec(w: &[f32], x: &[f32], out: &mut [f32]) {
    assert!(!x.is_empty(), "matvec: empty input");
    assert_eq!(
        Some(w.len()),
        x.len().checked_mul(out.len()),
        "matvec: the weight is not out x in"
    );
    for (row, out) in w.chunks_exact(x.len()).zip(out) {
        *out = dot(row, x);
    }
}

/// [`matvec`] for each row of `n_in` elements in `x`. The results are the rows
/// of `out`, as in ggml's `mul_mat`.
pub fn matmul(w: &[f32], x: &[f32], n_in: usize, out: &mut [f32]) {
    assert!(n_in > 0, "matmul: empty input rows");
    assert!(
        w.len().is_multiple_of(n_in),
        "matmul: the weight is not whole rows"
    );
    assert!(
        x.len().is_multiple_of(n_in),
        "matmul: the input is not whole rows"
    );
    let n_out = w.len() / n_in;
    assert_eq!(
        Some(out.len()),
        n_out.checked_mul(x.len() / n_in),
        "matmul: the output is not inputs x out"
    );
    if n_out == 0 {
        return;
    }
    for (x, out) in x.chunks_exact(n_in).zip(out.chunks_exact_mut(n_out)) {
        matvec(w, x, out);
    }
}

/// `out = x * weight / sqrt(mean(x^2) + eps)`. The squares are summed in
/// `f64`, as ggml does.
pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    assert!(!x.is_empty(), "rms_norm: empty input");
    assert_eq!(x.len(), weight.len(), "rms_norm: weight length differs");
    assert_eq!(x.len(), out.len(), "rms_norm: output length differs");
    let sum = reduce(x, 0.0, |sum, v| sum + f64::from(v * v), |a, b| a + b);
    let scale = 1.0 / ((sum / x.len() as f64) as f32 + eps).sqrt();
    for ((out, x), w) in out.iter_mut().zip(x).zip(weight) {
        *out = x * scale * w;
    }
}

/// Replaces `x` with its softmax. The maximum is subtracted before `exp`, so
/// large inputs do not overflow.
///
/// An element of `-inf` is masked and becomes 0. A row with nothing else also
/// becomes 0, so it adds nothing to a weighted sum, and an empty row stays
/// empty. If any input is NaN or `+inf`, every output is NaN.
pub fn softmax(x: &mut [f32]) {
    // `>` is false for NaN, so `max` can be `-inf` when a NaN is present.
    let larger = |m, v| if v > m { v } else { m };
    let max = reduce(x, f32::NEG_INFINITY, larger, larger);
    if max == f32::NEG_INFINITY && !x.iter().any(|v| v.is_nan()) {
        // `-inf - max` would be NaN.
        x.fill(0.0);
        return;
    }
    for v in x.iter_mut() {
        *v = expf(*v - max);
    }
    let sum = reduce(x, 0.0, |sum, v| sum + v, |a, b| a + b);
    for v in x.iter_mut() {
        *v /= sum;
    }
}

/// `x * sigmoid(x)`. `-inf` gives NaN, as in ggml.
pub fn silu(x: f32) -> f32 {
    x / (1.0 + expf(-x))
}

/// `out = silu(gate) * up`.
pub fn swiglu(gate: &[f32], up: &[f32], out: &mut [f32]) {
    assert_eq!(gate.len(), up.len(), "swiglu: up length differs");
    assert_eq!(gate.len(), out.len(), "swiglu: output length differs");
    for ((out, &gate), up) in out.iter_mut().zip(gate).zip(up) {
        *out = silu(gate) * up;
    }
}

/// Fills `out[i]` with `base^(-i / out.len())`, the RoPE frequency of pair
/// `i` when RoPE rotates `2 * out.len()` elements. Computed in `f64`.
pub fn rope_freqs(base: f32, out: &mut [f32]) {
    let n = out.len();
    for (i, out) in out.iter_mut().enumerate() {
        *out = rope_freq(base, i, n) as f32;
    }
}

fn rope_freq(base: f32, i: usize, n: usize) -> f64 {
    f64::from(base).powf(-(i as f64) / n as f64)
}

/// [`rope_freqs`] with the frequency of pair `i` divided by `divisors[i]`,
/// which is Llama 3's `rope_freqs.weight`. The division is in `f64` too.
pub fn rope_freqs_with_divisors(base: f32, divisors: &[f32], out: &mut [f32]) {
    assert_eq!(
        divisors.len(),
        out.len(),
        "rope_freqs_with_divisors: one divisor per pair"
    );
    let n = out.len();
    for (i, (out, &divisor)) in out.iter_mut().zip(divisors).enumerate() {
        *out = (rope_freq(base, i, n) / f64::from(divisor)) as f32;
    }
}

/// Rotates pair `i` of one head by `position * freqs[i]`.
///
/// `head` is the part RoPE applies to, `2 * freqs.len()` elements. For a model
/// that rotates only the first `n_rot` elements of a head, pass
/// `&mut head[..n_rot]`. The `Neox` partner is then `n_rot / 2` away.
pub fn rope(head: &mut [f32], position: usize, freqs: &[f32], pairing: RopePairing) {
    assert_eq!(
        Some(head.len()),
        freqs.len().checked_mul(2),
        "rope: a head needs one frequency per pair"
    );
    for (i, &freq) in freqs.iter().enumerate() {
        let (a, b) = match pairing {
            RopePairing::Normal => (2 * i, 2 * i + 1),
            RopePairing::Neox => (i, i + freqs.len()),
        };
        let (sin, cos) = (position as f64 * f64::from(freq)).sin_cos();
        let (sin, cos) = (sin as f32, cos as f32);
        let (x, y) = (head[a], head[b]);
        head[a] = x * cos - y * sin;
        head[b] = x * sin + y * cos;
    }
}

/// Writes row `row` of a Q8_0 embedding table to `out`, whose length is the
/// row length. Reads only the `out.len() / 32` blocks of that row.
pub fn embedding_row_q8_0(table: &[BlockQ8_0], row: usize, out: &mut [f32]) {
    let (out, rest) = out.as_chunks_mut::<32>();
    assert!(
        !out.is_empty() && rest.is_empty(),
        "embedding_row_q8_0: the row length is not whole blocks"
    );
    assert!(
        table.len().is_multiple_of(out.len()),
        "embedding_row_q8_0: the table is not whole rows"
    );
    let rows = table.len() / out.len();
    assert!(
        row < rows,
        "embedding_row_q8_0: row {row} of a table with {rows}"
    );
    let blocks = &table[row * out.len()..][..out.len()];
    for (out, block) in out.iter_mut().zip(blocks) {
        let scale = f16_to_f32(block.d);
        for (out, &q) in out.iter_mut().zip(&block.qs) {
            *out = f32::from(q) * scale;
        }
    }
}

/// Decodes a little-endian f16. Private until #12 adds the conversions that
/// every quantised type shares.
fn f16_to_f32(bytes: [u8; 2]) -> f32 {
    let bits = u32::from(u16::from_le_bytes(bytes));
    let (exponent, mantissa) = (bits >> 10 & 31, bits & 1023);
    let magnitude = match exponent {
        // Subnormal: units of 2^-24.
        0 => mantissa as f32 / (1u32 << 24) as f32,
        // Infinity and NaN.
        31 => f32::from_bits(0x7f80_0000 | mantissa << 13),
        // The exponent bias is 15 in f16 and 127 in f32.
        _ => f32::from_bits((exponent + 112) << 23 | mantissa << 13),
    };
    f32::from_bits(magnitude.to_bits() | bits >> 15 << 31)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIZES: [usize; 8] = [1, 7, 31, 33, 127, 128, 129, 1000];
    const PAIRINGS: [RopePairing; 2] = [RopePairing::Normal, RopePairing::Neox];

    /// Deterministic values in about `[-2, 2]`. Each seed starts elsewhere in
    /// one sequence, so two operands never hold the same values.
    fn values(n: usize, seed: u32) -> Vec<f32> {
        (0..n as u32)
            .map(|i| {
                let x = (i + 1 + seed * 10_007).wrapping_mul(2_654_435_761);
                (x >> 8) as f32 / (1u32 << 22) as f32 - 2.0
            })
            .collect()
    }

    /// The error may be 1e-6 of `scale`, about 8 roundings.
    #[track_caller]
    fn close(got: f32, want: f64, scale: f64) {
        let err = (f64::from(got) - want).abs();
        assert!(err <= 1e-6 * scale, "got {got}, want {want}");
    }

    /// `sum(a * b)` in `f64`, and the sum of the magnitudes, which is the
    /// scale of its rounding error.
    fn dot_f64(a: &[f32], b: &[f32]) -> (f64, f64) {
        a.iter().zip(b).fold((0.0, 0.0), |(sum, scale), (&a, &b)| {
            let term = f64::from(a) * f64::from(b);
            (sum + term, scale + term.abs())
        })
    }

    fn norm_f64(x: &[f32]) -> f64 {
        dot_f64(x, x).0.sqrt()
    }

    #[test]
    fn dot_matches_f64() {
        for n in SIZES {
            let (a, b) = (values(n, 1), values(n, 2));
            let (want, scale) = dot_f64(&a, &b);
            close(dot(&a, &b), want, scale);
        }
        assert_eq!(dot(&[], &[]), 0.0);
    }

    #[test]
    fn matvec_matches_f64() {
        for n in SIZES {
            let (w, x) = (values(3 * n, 1), values(n, 2));
            let mut out = [0.0; 3];
            matvec(&w, &x, &mut out);
            for (row, got) in w.chunks_exact(n).zip(out) {
                let (want, scale) = dot_f64(row, &x);
                close(got, want, scale);
            }
        }
    }

    #[test]
    fn matmul_matches_f64_and_writes_one_row_per_input() {
        for n in SIZES {
            // Two inputs and three outputs, so a transposed result differs.
            let (w, x) = (values(3 * n, 1), values(2 * n, 2));
            let mut out = [0.0; 6];
            matmul(&w, &x, n, &mut out);
            for (x, out) in x.chunks_exact(n).zip(out.as_chunks::<3>().0) {
                for (row, &got) in w.chunks_exact(n).zip(out) {
                    let (want, scale) = dot_f64(row, x);
                    close(got, want, scale);
                }
            }
        }
    }

    #[test]
    fn matmul_with_no_outputs_does_nothing() {
        matmul(&[], &[1.0; 4], 2, &mut []);
    }

    #[test]
    fn rms_norm_matches_f64_with_eps_inside_the_root() {
        for n in SIZES {
            for eps in [1e-6f32, 1e-5, 0.5] {
                let (x, w) = (values(n, 3), values(n, 4));
                let mut out = vec![0.0; n];
                rms_norm(&x, &w, eps, &mut out);
                let mean = dot_f64(&x, &x).0 / n as f64;
                for i in 0..n {
                    let want = f64::from(x[i]) * f64::from(w[i]) / (mean + f64::from(eps)).sqrt();
                    close(out[i], want, want.abs());
                }
            }
        }
    }

    #[test]
    fn rms_norm_adds_the_squares_in_f64() {
        // In `f32`, 2^24 + 1 is 2^24, so most of the ones would be lost.
        let mut x = [1.0; 1000];
        x[0] = 4096.0;
        let mut out = [0.0; 1000];
        rms_norm(&x, &[1.0; 1000], 1e-6, &mut out);
        let want = ((4096f64.powi(2) + 999.0) / 1000.0 + 1e-6).sqrt().recip();
        close(out[999], want, want);
    }

    #[test]
    fn softmax_uses_the_ported_expf() {
        // The platform's `exp` differs in the last bit for some of these.
        for i in 1..1000 {
            let v = i as f32 / -100.0;
            let mut x = [0.0, v];
            softmax(&mut x);
            let sum = 1.0 + expf(v);
            assert_eq!(x, [1.0 / sum, expf(v) / sum], "{v}");
        }
    }

    #[test]
    fn softmax_matches_f64_and_survives_large_inputs() {
        for n in SIZES {
            for shift in [0.0f32, 1000.0, -1000.0] {
                let x: Vec<f32> = values(n, 5).iter().map(|v| v + shift).collect();
                let mut out = x.clone();
                softmax(&mut out);
                let exp = |v: f32| (f64::from(v) - f64::from(shift)).exp();
                let sum: f64 = x.iter().map(|&v| exp(v)).sum();
                for i in 0..n {
                    close(out[i], exp(x[i]) / sum, exp(x[i]) / sum);
                }
            }
        }
    }

    #[test]
    fn softmax_gives_a_masked_element_zero() {
        for n in SIZES {
            let mut x = values(n + 1, 5);
            let mut unmasked = x[..n].to_vec();
            x[n] = f32::NEG_INFINITY;
            softmax(&mut x);
            softmax(&mut unmasked);
            assert_eq!(x[n], 0.0);
            for (got, want) in x.into_iter().zip(unmasked) {
                close(got, f64::from(want), f64::from(want));
            }
        }
    }

    #[test]
    fn softmax_of_a_fully_masked_row_is_zero() {
        for n in SIZES {
            let mut x = vec![f32::NEG_INFINITY; n];
            softmax(&mut x);
            assert!(x.iter().all(|&v| v == 0.0), "{x:?}");
        }
        softmax(&mut []);
    }

    #[test]
    fn softmax_does_not_hide_nan() {
        // The last element is in the tail of the reductions, the first is not.
        for n in SIZES {
            for at in [0, n - 1] {
                for rest in [1.0, f32::NEG_INFINITY] {
                    let mut x = vec![rest; n];
                    x[at] = f32::NAN;
                    softmax(&mut x);
                    assert!(x.iter().all(|v| v.is_nan()), "{x:?}");
                }
            }
        }
        // Infinity has no finite share either.
        let mut x = [1.0, f32::INFINITY];
        softmax(&mut x);
        assert!(x.iter().all(|v| v.is_nan()), "{x:?}");
    }

    #[test]
    fn silu_matches_f64() {
        for x in values(1000, 6).into_iter().chain([-80.0, 0.0, 80.0]) {
            let v = f64::from(x);
            let want = v / (1.0 + (-v).exp());
            close(silu(x), want, want.abs());
        }
    }

    #[test]
    fn silu_has_the_bits_of_ggml() {
        // Printed by the NEON `ggml_v_silu` at the pinned commit. A correctly
        // rounded `exp` gives other bits for each.
        for (x, bits) in [
            (-9.16, 0xba7c_7ea9),
            (-5.83, 0xbc8b_e8db),
            (-4.35, 0xbd63_09c3),
            (-0.28, 0xbdf6_d6e3),
        ] {
            let got = silu(x).to_bits();
            assert_eq!(got, bits, "silu({x}) = {got:#010x}, not {bits:#010x}");
        }
    }

    #[test]
    fn silu_far_from_zero_is_zero_or_the_input() {
        assert_eq!(silu(-1000.0), 0.0);
        assert_eq!(silu(1000.0), 1000.0);
        assert_eq!(silu(f32::INFINITY), f32::INFINITY);
        assert!(silu(f32::NAN).is_nan());
        assert!(silu(f32::NEG_INFINITY).is_nan());
    }

    #[test]
    fn swiglu_matches_f64() {
        for n in SIZES {
            let (gate, up) = (values(n, 6), values(n, 7));
            let mut out = vec![0.0; n];
            swiglu(&gate, &up, &mut out);
            for i in 0..n {
                let gate = f64::from(gate[i]);
                let want = gate / (1.0 + (-gate).exp()) * f64::from(up[i]);
                close(out[i], want, want.abs());
            }
        }
    }

    #[test]
    fn rope_freqs_are_rounded_once_from_f64() {
        for n in SIZES {
            for base in [10_000.0f32, 1_000_000.0] {
                // Llama 3's divisors run from 1 to 8.
                let divisors: Vec<f32> = values(n, 9).iter().map(|v| v + 3.7).collect();
                let (mut plain, mut divided) = (vec![0.0; n], vec![0.0; n]);
                rope_freqs(base, &mut plain);
                rope_freqs_with_divisors(base, &divisors, &mut divided);
                for i in 0..n {
                    let want = (-(i as f64) / n as f64 * f64::from(base).ln()).exp();
                    for (got, want) in [
                        (plain[i], want),
                        (divided[i], want / f64::from(divisors[i])),
                    ] {
                        // Half the spacing of `f32`, and a little for `f64`.
                        let err = (f64::from(got) / want - 1.0).abs();
                        assert!(err <= 0.500_001 / f64::from(1u32 << 23), "{got} {want}");
                    }
                }
            }
        }
    }

    #[test]
    fn rope_freqs_are_the_published_formula() {
        let mut freqs = [0.0; 4];
        rope_freqs(10_000.0, &mut freqs);
        assert_eq!(freqs, [1.0, 0.1, 0.01, 0.001]);
        rope_freqs_with_divisors(10_000.0, &[1.0, 2.0, 4.0, 8.0], &mut freqs);
        assert_eq!(freqs, [1.0, 0.05, 0.0025, 0.000125]);
    }

    #[test]
    fn rope_rotates_the_named_pairs() {
        // One quarter turn: (x, y) becomes (-y, x).
        let freqs = [std::f32::consts::FRAC_PI_2; 2];
        for (pairing, want) in [
            (RopePairing::Normal, [-2.0, 1.0, -4.0, 3.0]),
            (RopePairing::Neox, [-3.0, -4.0, 1.0, 2.0]),
        ] {
            let mut head = [1.0, 2.0, 3.0, 4.0];
            rope(&mut head, 1, &freqs, pairing);
            for (got, want) in head.into_iter().zip(want) {
                close(got, want, 4.0);
            }
        }
    }

    #[test]
    fn rope_on_the_first_n_rot_elements_leaves_the_rest() {
        let freqs = [std::f32::consts::FRAC_PI_2; 2];
        for (pairing, want) in [
            (RopePairing::Normal, [-2.0, 1.0, -4.0, 3.0, 5.0, 6.0]),
            (RopePairing::Neox, [-3.0, -4.0, 1.0, 2.0, 5.0, 6.0]),
        ] {
            let mut head = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
            let n_rot = 2 * freqs.len();
            rope(&mut head[..n_rot], 1, &freqs, pairing);
            for (got, want) in head.into_iter().zip(want) {
                close(got, want, 4.0);
            }
            assert_eq!(head[n_rot..], [5.0, 6.0]);
        }
    }

    /// `values(2 * n, seed)` after RoPE at `position`, with base 10,000.
    fn rotated(n: usize, seed: u32, position: usize, pairing: RopePairing) -> Vec<f32> {
        let mut freqs = vec![0.0; n];
        rope_freqs(10_000.0, &mut freqs);
        let mut head = values(2 * n, seed);
        rope(&mut head, position, &freqs, pairing);
        head
    }

    #[test]
    fn rope_matches_f64() {
        for n in SIZES {
            let mut freqs = vec![0.0; n];
            rope_freqs(10_000.0, &mut freqs);
            let head = values(2 * n, 7);
            for position in [1, 505, 40_000] {
                for pairing in PAIRINGS {
                    let got = rotated(n, 7, position, pairing);
                    for (i, &freq) in freqs.iter().enumerate() {
                        let (a, b) = match pairing {
                            RopePairing::Normal => (2 * i, 2 * i + 1),
                            RopePairing::Neox => (i, n + i),
                        };
                        let (x, y) = (f64::from(head[a]), f64::from(head[b]));
                        let angle = position as f64 * f64::from(freq);
                        let scale = x.hypot(y);
                        close(got[a], x * angle.cos() - y * angle.sin(), scale);
                        close(got[b], x * angle.sin() + y * angle.cos(), scale);
                    }
                }
            }
        }
    }

    #[test]
    fn rope_is_the_identity_at_position_zero() {
        for n in SIZES {
            for pairing in PAIRINGS {
                assert_eq!(rotated(n, 7, 0, pairing), values(2 * n, 7));
            }
        }
    }

    #[test]
    fn rope_preserves_the_norm() {
        for n in SIZES {
            for pairing in PAIRINGS {
                let want = norm_f64(&values(2 * n, 7));
                let got = norm_f64(&rotated(n, 7, 505, pairing));
                assert!((got - want).abs() <= 1e-6 * want, "{got} {want}");
            }
        }
    }

    #[test]
    fn rope_products_depend_only_on_the_distance() {
        for n in SIZES {
            for pairing in PAIRINGS {
                let product = |m, k| {
                    let (q, k) = (rotated(n, 7, m, pairing), rotated(n, 8, k, pairing));
                    dot_f64(&q, &k).0
                };
                let scale = norm_f64(&values(2 * n, 7)) * norm_f64(&values(2 * n, 8));
                let (near, far) = (product(9, 4), product(505, 500));
                assert!((near - far).abs() <= 1e-6 * scale, "{near} {far}");
                // Another distance gives another product.
                let other = product(9, 5);
                assert!((near - other).abs() > 1e-4 * scale, "{near} {other}");
            }
        }
    }

    #[test]
    fn f16_matches_its_definition_for_every_pattern() {
        for bits in 0..=u16::MAX {
            let got = f16_to_f32(bits.to_le_bytes());
            let (exponent, mantissa) = (bits >> 10 & 31, f64::from(bits & 1023));
            let magnitude = match exponent {
                0 => mantissa / f64::from(1u32 << 24),
                31 if mantissa == 0.0 => f64::INFINITY,
                31 => f64::NAN,
                _ => (1024.0 + mantissa) * f64::from(1u32 << exponent) / f64::from(1u32 << 25),
            };
            assert_eq!(got.is_sign_negative(), bits >> 15 == 1, "{bits:#06x}");
            assert_eq!(got.is_nan(), magnitude.is_nan(), "{bits:#06x}");
            if !got.is_nan() {
                assert_eq!(f64::from(got.abs()), magnitude, "{bits:#06x}");
            }
        }
    }

    #[test]
    fn embedding_row_reads_only_its_own_blocks() {
        // f16 scales: 0.25, -1.5, and the smallest subnormal, 2^-24.
        let smallest = 1.0 / f64::from(1u32 << 24);
        let scales = [(0x3400u16, 0.25), (0xbe00, -1.5), (0x0001, smallest)];
        for blocks in 1..=scales.len() {
            for row in 0..3 {
                // A block of another row would put NaN in the output.
                let nan = BlockQ8_0 {
                    d: 0x7e00u16.to_le_bytes(),
                    qs: [1; 32],
                };
                let mut table = vec![nan; 3 * blocks];
                for (b, &(scale, _)) in scales[..blocks].iter().enumerate() {
                    table[row * blocks + b] = BlockQ8_0 {
                        d: scale.to_le_bytes(),
                        qs: std::array::from_fn(|i| (i as i8 - 16) * 8 + b as i8),
                    };
                }
                let mut out = vec![f32::NAN; 32 * blocks];
                embedding_row_q8_0(&table, row, &mut out);
                for (i, got) in out.into_iter().enumerate() {
                    let q = (i % 32) as f64 * 8.0 - 128.0 + (i / 32) as f64;
                    assert_eq!(f64::from(got), q * scales[i / 32].1, "element {i}");
                }
            }
        }
    }

    #[test]
    fn shapes_that_do_not_fit_are_rejected() {
        #[track_caller]
        fn rejects(message: &str, op: impl FnOnce() + std::panic::UnwindSafe) {
            let panic = std::panic::catch_unwind(op).expect_err(message);
            let text = panic
                .downcast_ref::<String>()
                .map(String::as_str)
                .or(panic.downcast_ref::<&str>().copied())
                .unwrap();
            assert!(text.contains(message), "{text}");
        }
        let block = BlockQ8_0 {
            d: [0; 2],
            qs: [0; 32],
        };
        rejects("dot: lengths", || _ = dot(&[0.0; 2], &[0.0; 3]));
        rejects("matvec: empty", || matvec(&[], &[], &mut [0.0]));
        rejects("matvec: the weight", || {
            matvec(&[0.0; 5], &[0.0; 2], &mut [0.0; 2]);
        });
        rejects("matmul: empty", || matmul(&[], &[], 0, &mut []));
        rejects("matmul: the weight", || {
            matmul(&[0.0; 5], &[0.0; 2], 2, &mut [0.0; 2]);
        });
        rejects("matmul: the input", || {
            matmul(&[0.0; 4], &[0.0; 3], 2, &mut [0.0; 2]);
        });
        for len in [3, 5] {
            rejects("matmul: the output", || {
                matmul(&[0.0; 4], &[0.0; 4], 2, &mut vec![0.0; len]);
            });
        }
        // Both slices are whole rows of 2 as well, but not for this output.
        rejects("matmul: the output", || {
            matmul(&[0.0; 8], &[0.0; 4], 2, &mut [0.0; 2]);
        });
        rejects("rms_norm: empty", || rms_norm(&[], &[], 0.1, &mut []));
        rejects("rms_norm: weight", || {
            rms_norm(&[0.0; 2], &[0.0; 1], 0.1, &mut [0.0; 2]);
        });
        rejects("rms_norm: output", || {
            rms_norm(&[0.0; 2], &[0.0; 2], 0.1, &mut [0.0; 1]);
        });
        rejects("swiglu: up", || swiglu(&[0.0; 2], &[0.0; 1], &mut [0.0; 2]));
        rejects("swiglu: output", || {
            swiglu(&[0.0; 2], &[0.0; 2], &mut [0.0; 1]);
        });
        rejects("rope_freqs_with_divisors: ", || {
            rope_freqs_with_divisors(1e4, &[1.0; 2], &mut [0.0; 3]);
        });
        rejects("rope: a head", || {
            rope(&mut [0.0; 6], 1, &[1.0; 2], RopePairing::Neox);
        });
        for len in [0, 31, 33] {
            rejects("embedding_row_q8_0: the row length", || {
                embedding_row_q8_0(&[block; 2], 0, &mut vec![0.0; len]);
            });
        }
        rejects("embedding_row_q8_0: the table", || {
            embedding_row_q8_0(&[block; 3], 0, &mut [0.0; 64]);
        });
        for row in [2, usize::MAX] {
            rejects("embedding_row_q8_0: row", || {
                embedding_row_q8_0(&[block; 4], row, &mut [0.0; 64]);
            });
        }
    }
}
