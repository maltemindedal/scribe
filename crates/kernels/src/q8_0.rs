//! The scalar Q8_0 kernels: the activation quantiser and the integer products.
//!
//! `docs/numerics.md` has the rules, which every SIMD kernel has to follow bit
//! for bit. That is why each rounding is written out here: no `mul_add`, no
//! partial sums and no division where the rule has a product.

use crate::BlockQ8_0;
use crate::scalar::{f16_to_f32, f32_to_f16};

/// The scale of a block that cannot hold its values.
const NAN: u16 = 0x7e00;

/// Quantises `x` to Q8_0, 32 values per block.
///
/// Every integer is in `[-127, 127]`. A block whose scale rounds to 0 as `f16`
/// becomes zeros. A block with a NaN or an infinity, or with a scale that is
/// too large for `f16`, gets a NaN scale, so every product with it is NaN.
pub fn quantize_row_q8_0(x: &[f32], out: &mut [BlockQ8_0]) {
    let (x, rest) = x.as_chunks::<32>();
    assert!(
        rest.is_empty() && x.len() == out.len(),
        "quantize_row_q8_0: the values are not 32 per block"
    );
    for (x, out) in x.iter().zip(out) {
        *out = quantize_block(x);
    }
}

fn quantize_block(x: &[f32; 32]) -> BlockQ8_0 {
    let mut amax = 0.0;
    for v in x.map(f32::abs) {
        // No number is larger than a NaN, so a NaN stays.
        if v > amax || v.is_nan() {
            amax = v;
        }
    }
    let d = amax / 127.0;
    let (scale, id) = match f32_to_f16(d) {
        0 => (0, 0.0),
        // Infinity and every NaN. `x * 0` can be NaN, and becomes 0 below.
        0x7c00.. => (NAN, 0.0),
        scale => (scale, 1.0 / d),
    };
    BlockQ8_0 {
        d: scale.to_le_bytes(),
        qs: x.map(|v| to_integer(v * id)),
    }
}

/// Rounds to an integer with ties to even. The clamp keeps -128 out: the AVX2
/// kernel of ggml takes the absolute value of one side, and `i8` has no 128.
fn to_integer(v: f32) -> i8 {
    v.round_ties_even().clamp(-127.0, 127.0) as i8
}

/// The product of a weight row and an activation, both of `n` values.
///
/// The integers of a block are added exactly. Then each block adds one `f32`
/// term, first block first.
pub fn vec_dot_q8_0_q8_0(n: usize, w: &[BlockQ8_0], x: &[BlockQ8_0]) -> f32 {
    let whole = |blocks: &[BlockQ8_0]| blocks.len().checked_mul(32) == Some(n);
    assert!(
        whole(w) && whole(x),
        "vec_dot_q8_0_q8_0: a side is not {n} values"
    );
    dot(w, x)
}

fn dot(w: &[BlockQ8_0], x: &[BlockQ8_0]) -> f32 {
    let mut sum = 0.0;
    for (w, x) in w.iter().zip(x) {
        let products = w.qs.iter().zip(&x.qs);
        let i: i32 = products.map(|(&w, &x)| i32::from(w) * i32::from(x)).sum();
        sum += i as f32 * (scale(w) * scale(x));
    }
    sum
}

fn scale(block: &BlockQ8_0) -> f32 {
    f16_to_f32(u16::from_le_bytes(block.d))
}

/// `out[r]` is the product of row `r` of `w` and the activation `x`. Each row
/// has as many blocks as `x`.
pub fn matvec_q8_0(w: &[BlockQ8_0], x: &[BlockQ8_0], out: &mut [f32]) {
    assert!(!x.is_empty(), "matvec_q8_0: empty input");
    assert_eq!(
        Some(w.len()),
        x.len().checked_mul(out.len()),
        "matvec_q8_0: the weight is not out x in"
    );
    for (row, out) in w.chunks_exact(x.len()).zip(out) {
        *out = dot(row, x);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small generator, so that a failure can be repeated.
    struct Random(u64);

    impl Random {
        fn next(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 33) as u32
        }

        /// Any value in `[-1, 1)`.
        fn unit(&mut self) -> f32 {
            (self.next() >> 7) as f32 / (1u32 << 23) as f32 - 1.0
        }

        /// 32 values whose largest magnitude is anywhere from 2^-17 to 2^20,
        /// so that `f16` holds the scale.
        fn activation(&mut self) -> [f32; 32] {
            let scale = f32::powi(2.0, (self.next() % 38) as i32 - 17);
            [(); 32].map(|()| self.unit() * scale)
        }

        /// Any integers, -128 included, and a normal scale of either sign.
        fn weight(&mut self) -> BlockQ8_0 {
            let exponent = 1 + self.next() % 25;
            let d = (self.next() & 0x83ff | exponent << 10) as u16;
            BlockQ8_0 {
                d: d.to_le_bytes(),
                qs: [(); 32].map(|()| self.next() as i8),
            }
        }
    }

    fn block(d: f32, qs: [i8; 32]) -> BlockQ8_0 {
        let d = f32_to_f16(d).to_le_bytes();
        BlockQ8_0 { d, qs }
    }

    fn quantized(x: &[f32; 32]) -> BlockQ8_0 {
        let mut out = [block(1.0, [99; 32])];
        quantize_row_q8_0(x, &mut out);
        out[0]
    }

    /// The first values of a block, and zeros after them.
    fn values(first: &[f32]) -> [f32; 32] {
        let mut x = [0.0; 32];
        x[..first.len()].copy_from_slice(first);
        x
    }

    /// The rule of `docs/numerics.md`, written another way: each step in `f64`,
    /// rounded to `f32` once. For a finite block with a scale that `f16` holds.
    fn rule(x: &[f32; 32]) -> (f32, [i8; 32]) {
        let amax = x
            .iter()
            .map(|v| v.abs())
            .fold(0.0, |m, v| if v > m { v } else { m });
        let d = (f64::from(amax) / 127.0) as f32;
        let id = (1.0 / f64::from(d)) as f32;
        let q = x.map(|v| {
            let product = f64::from((f64::from(v) * f64::from(id)) as f32);
            let below = product.floor();
            let up = match product - below {
                0.5 => below as i64 % 2 != 0,
                part => part > 0.5,
            };
            (below as i64 + i64::from(up)).clamp(-127, 127) as i8
        });
        (d, q)
    }

    #[test]
    fn the_quantiser_follows_the_rule_on_random_blocks() {
        let mut random = Random(24);
        for _ in 0..20_000 {
            let x = random.activation();
            let got = quantized(&x);
            let (d, q) = rule(&x);
            assert_eq!((got.d, got.qs), (f32_to_f16(d).to_le_bytes(), q), "{x:?}");
            assert!(!got.qs.contains(&-128));
        }
    }

    /// The largest value is 127, so the scale is 1 and the halves are exact.
    #[test]
    fn halves_go_to_the_even_integer() {
        let x = [
            127.0, 0.5, 1.5, 2.5, 3.5, 125.5, 126.5, -0.5, -1.5, -2.5, -125.5, -126.5,
        ];
        let got = quantized(&values(&x));
        assert_eq!(scale(&got), 1.0);
        let want = [127, 0, 2, 2, 4, 126, 126, 0, -2, -2, -126, -126];
        assert_eq!(got.qs[..12], want);
    }

    /// Random blocks almost never tell a product with `1 / d` from a division by
    /// `d`. In these the division gives the last number.
    #[test]
    fn a_value_is_multiplied_by_the_reciprocal_of_the_scale() {
        for (amax, v, want, divided) in [
            (0x3fe5_d13b, 0x3f65_d13b, 63, 64),
            (0x3fdf_7542, 0x3f71_0d9c, 69, 68),
            (0x3fee_d539, 0x3fea_21a8, 124, 125),
        ] {
            let (amax, v) = (f32::from_bits(amax), f32::from_bits(v));
            assert_eq!(quantized(&values(&[amax, v])).qs[1], want);
            assert_eq!((v / (amax / 127.0)).round_ties_even(), divided as f32);
        }
    }

    #[test]
    fn an_integer_outside_the_range_is_clamped() {
        // The quantiser itself cannot get this far out: the largest value of a
        // block gives 127 with an error of less than 1e-4.
        for (v, want) in [
            (127.6, 127),
            (128.0, 127),
            (1e30, 127),
            (127.0, 127),
            (126.4, 126),
        ] {
            assert_eq!(to_integer(v), want, "{v}");
            assert_eq!(to_integer(-v), -want, "-{v}");
        }
    }

    #[test]
    fn the_largest_value_of_either_sign_becomes_127() {
        let mut random = Random(1);
        for _ in 0..20_000 {
            let mut x = random.activation();
            let largest = x
                .iter()
                .fold(0.0, |m: f32, v| if v.abs() > m { v.abs() } else { m });
            (x[3], x[30]) = (largest, -largest);
            let got = quantized(&x);
            assert_eq!((got.qs[3], got.qs[30]), (127, -127), "{largest}");
        }
    }

    #[test]
    fn a_row_has_one_scale_per_block_and_a_zero_block_is_zeros() {
        let mut x = [0.0; 96];
        (x[5], x[70]) = (-254.0, 63.5);
        let mut out = [block(1.0, [99; 32]); 3];
        quantize_row_q8_0(&x, &mut out);
        assert_eq!(out.each_ref().map(scale), [2.0, 0.0, 0.5]);
        assert_eq!((out[0].qs[5], out[2].qs[6]), (-127, 127));
        assert_eq!((out[1].d, out[1].qs), ([0, 0], [0; 32]));
        // A negative zero has no sign left.
        assert_eq!(quantized(&[-0.0; 32]).d, [0, 0]);
    }

    /// What a block stands for is within half a step of its values, and within
    /// the rounding of the scale to `f16`.
    #[test]
    fn a_block_stands_for_its_values() {
        let mut random = Random(7);
        for _ in 0..20_000 {
            let x = random.activation();
            let got = quantized(&x);
            let d = f64::from(rule(&x).0);
            let step = f64::from(scale(&got));
            for (v, q) in x.iter().zip(got.qs) {
                let error = (f64::from(*v) - f64::from(q) * step).abs();
                let bound = 0.5001 * d + 127.0 * (d - step).abs();
                assert!(error <= bound, "{v}: {q} * {step}");
            }
        }
    }

    /// The largest value whose scale rounds to 0 as `f16`, which is a scale of
    /// 2^-25, and the next one.
    const TINY: f32 = 127.0 / (1u32 << 25) as f32;
    /// The smallest value whose scale rounds to infinity as `f16`.
    const HUGE: f32 = 65_520.0 * 127.0;

    #[test]
    fn a_scale_that_f16_rounds_to_zero_gives_a_zero_block() {
        // 1 / d is infinite for the last three.
        for v in [TINY, 1e-20, 1e-37, 1e-40, f32::from_bits(1)] {
            let got = quantized(&values(&[v, -v, v / 2.0]));
            assert_eq!((got.d, got.qs), ([0, 0], [0; 32]), "{v:e}");
            // So a value loses at most this much.
            assert!(v < 3.8e-6);
        }
        let next = quantized(&values(&[TINY.next_up().next_up()]));
        assert_eq!((next.d, next.qs[0]), ([1, 0], 127));
    }

    #[test]
    fn a_scale_that_f16_cannot_hold_gives_nan() {
        for bad in [
            f32::NAN,
            -f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            HUGE,
            -HUGE,
            f32::MAX,
        ] {
            // ggml's scalar quantiser forgets a NaN that is not the last value.
            for i in [0, 13, 31] {
                let mut x = [1.0; 32];
                x[i] = bad;
                let got = quantized(&x);
                assert_eq!(
                    (got.d, got.qs),
                    (0x7e00u16.to_le_bytes(), [0; 32]),
                    "{bad} at {i}"
                );
                // Zero weights do not hide it.
                for w in [
                    block(1.0, [3; 32]),
                    block(1.0, [0; 32]),
                    block(0.0, [0; 32]),
                ] {
                    assert!(vec_dot_q8_0_q8_0(32, &[w], &[got]).is_nan());
                }
            }
        }
        let last = quantized(&values(&[HUGE.next_down()]));
        assert_eq!((scale(&last), last.qs[0]), (65_504.0, 127));
    }

    /// One row by the rule, in `f64` with one rounding to `f32` per step.
    fn dot_by_the_rule<'a>(blocks: impl Iterator<Item = (&'a BlockQ8_0, &'a BlockQ8_0)>) -> f32 {
        blocks.fold(0.0, |sum: f32, (w, x)| {
            let i: i64 = (0..32)
                .map(|j| i64::from(w.qs[j]) * i64::from(x.qs[j]))
                .sum();
            let term = (i as f64 * f64::from(scale(w)) * f64::from(scale(x))) as f32;
            (f64::from(sum) + f64::from(term)) as f32
        })
    }

    fn random_row(random: &mut Random, blocks: usize) -> (Vec<BlockQ8_0>, Vec<BlockQ8_0>) {
        let w = (0..blocks).map(|_| random.weight()).collect();
        let x = (0..blocks)
            .map(|_| quantized(&random.activation()))
            .collect();
        (w, x)
    }

    #[test]
    fn a_dot_has_the_bits_of_the_rule() {
        let mut random = Random(100);
        let mut reversed_differs = 0;
        for i in 0..3_000 {
            let blocks = i % 100;
            let (w, x) = random_row(&mut random, blocks);
            let got = vec_dot_q8_0_q8_0(32 * blocks, &w, &x).to_bits();
            assert_eq!(got, dot_by_the_rule(w.iter().zip(&x)).to_bits(), "{i}");
            let reversed = dot_by_the_rule(w.iter().zip(&x).rev());
            reversed_differs += usize::from(got != reversed.to_bits());
        }
        // The data can tell the orders apart.
        assert!(reversed_differs > 1_500, "{reversed_differs}");
    }

    /// The terms are 1, 2^24 and -2^24. Only the order of the rule gives 0. Two
    /// partial sums, or the blocks in reverse, give 1.
    #[test]
    fn a_dot_adds_the_blocks_first_to_last() {
        let one = block(1.0, values(&[1.0]).map(|v| v as i8));
        let w = [one, block(128.0, [64; 32]), block(-128.0, [64; 32])];
        let x = [one, block(1.0, [64; 32]), block(1.0, [64; 32])];
        assert_eq!(vec_dot_q8_0_q8_0(96, &w, &x), 0.0);
        let back = |b: &[BlockQ8_0; 3]| [b[2], b[1], b[0]];
        assert_eq!(vec_dot_q8_0_q8_0(96, &back(&w), &back(&x)), 1.0);
    }

    #[test]
    fn a_dot_of_the_largest_integers_is_exact() {
        for (w, want) in [(-128, -520_192.0), (127, 516_128.0)] {
            let w = block(1.0, [w; 32]);
            let x = block(1.0, [127; 32]);
            assert_eq!(vec_dot_q8_0_q8_0(32, &[w], &[x]), want);
        }
    }

    #[test]
    fn a_dot_without_a_nonzero_term_is_positive_zero() {
        // 0 * -1 is -0, and the sum starts at +0.
        let (w, x) = (block(-1.0, [0; 32]), block(1.0, [5; 32]));
        assert_eq!(vec_dot_q8_0_q8_0(32, &[w], &[x]).to_bits(), 0);
        assert_eq!(vec_dot_q8_0_q8_0(0, &[], &[]).to_bits(), 0);
    }

    /// The values that both sides stand for, multiplied and added in `f64`.
    /// Each block rounds twice, so the error is at most that many half units.
    #[test]
    fn a_dot_matches_the_dequantised_values() {
        let mut random = Random(12);
        for i in 0..2_000 {
            let blocks = 1 + i % 99;
            let (w, x) = random_row(&mut random, blocks);
            let (mut want, mut size) = (0.0, 0.0);
            for (w, x) in w.iter().zip(&x) {
                let (mut a, mut b) = ([0.0; 32], [0.0; 32]);
                crate::dequantize::q8_0(w, &mut a);
                crate::dequantize::q8_0(x, &mut b);
                let terms = a.iter().zip(&b).map(|(a, b)| f64::from(*a) * f64::from(*b));
                let term: f64 = terms.sum();
                want += term;
                size += term.abs();
            }
            let error = (f64::from(vec_dot_q8_0_q8_0(32 * blocks, &w, &x)) - want).abs();
            let bound = (blocks + 1) as f64 * size / f64::from(1u32 << 24);
            assert!(error <= bound, "{i}: {error:e} is over {bound:e}");
        }
    }

    #[test]
    fn a_matvec_has_one_dot_per_row() {
        let mut random = Random(5);
        // Three rows of two blocks, so that columns in place of rows do not fit.
        let (w, _) = random_row(&mut random, 6);
        let (_, x) = random_row(&mut random, 2);
        let mut out = [0.0; 3];
        matvec_q8_0(&w, &x, &mut out);
        for (row, got) in w.as_chunks::<2>().0.iter().zip(out) {
            assert_eq!(got.to_bits(), vec_dot_q8_0_q8_0(64, row, &x).to_bits());
        }
        matvec_q8_0(&[], &x, &mut []);
    }

    #[test]
    #[should_panic(expected = "quantize_row_q8_0: the values are not 32 per block")]
    fn a_quantiser_needs_whole_blocks() {
        quantize_row_q8_0(&[0.0; 33], &mut [block(0.0, [0; 32])]);
    }

    #[test]
    #[should_panic(expected = "vec_dot_q8_0_q8_0: a side is not 64 values")]
    fn a_dot_needs_as_many_blocks_on_both_sides() {
        let b = block(1.0, [1; 32]);
        vec_dot_q8_0_q8_0(64, &[b, b], &[b]);
    }

    #[test]
    #[should_panic(expected = "vec_dot_q8_0_q8_0: a side is not 33 values")]
    fn a_dot_needs_whole_blocks() {
        let b = block(1.0, [1; 32]);
        vec_dot_q8_0_q8_0(33, &[b], &[b]);
    }

    #[test]
    #[should_panic(expected = "matvec_q8_0: the weight is not out x in")]
    fn a_matvec_checks_its_shape() {
        let b = block(1.0, [1; 32]);
        matvec_q8_0(&[b; 5], &[b; 2], &mut [0.0; 3]);
    }

    #[test]
    #[should_panic(expected = "matvec_q8_0: empty input")]
    fn a_matvec_needs_an_input() {
        matvec_q8_0(&[], &[], &mut []);
    }
}
