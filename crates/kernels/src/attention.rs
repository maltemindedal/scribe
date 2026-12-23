//! Attention over the keys and values of one KV head, without a buffer of
//! scores. `docs/numerics.md` has the order of the operations.

use crate::Kernels;
use crate::scalar::expf;

/// The softmax of one query head over the positions seen so far.
#[derive(Clone, Copy, Debug, Default)]
pub struct Running {
    /// The largest score. Its position has the weight 1.
    max: f32,
    /// The sum of the weights.
    sum: f32,
}

/// `y *= a`.
pub fn scale(a: f32, y: &mut [f32]) {
    for y in y {
        *y *= a;
    }
}

/// `out[h] = sum(softmax(factor * queries[h] . keys)[p] * values[p])` over the
/// positions `p`, for each query head `h` that shares this KV head.
///
/// `keys` and `values` have one row per position, in order, and `running` has
/// one element per query head, whose old value does not matter. The width of a
/// row follows from it. The keys and values are read once, for all heads.
///
/// The softmax is computed online: a weight is relative to the largest score so
/// far, and a larger score scales down what is already in `out`. So no row of
/// scores is ever held, and the result does not depend on what follows the last
/// position.
///
/// The dot products and the sums are those of `kernels`, which has no effect on
/// the bits.
///
/// The special cases are those of [`softmax`](crate::scalar::softmax): a score
/// of `-inf` is masked, a head with no other score gives 0, and a score of NaN
/// or `+inf` gives NaN.
pub fn attend(
    kernels: &Kernels,
    queries: &[f32],
    keys: &[f32],
    values: &[f32],
    factor: f32,
    running: &mut [Running],
    out: &mut [f32],
) {
    assert!(!queries.is_empty(), "attend: no queries");
    assert!(
        !running.is_empty() && queries.len().is_multiple_of(running.len()),
        "attend: the queries are not whole heads"
    );
    let width = queries.len() / running.len();
    assert_eq!(queries.len(), out.len(), "attend: output length differs");
    assert_eq!(keys.len(), values.len(), "attend: value length differs");
    assert!(
        keys.len().is_multiple_of(width),
        "attend: the keys are not whole rows"
    );
    out.fill(0.0);
    running.fill(Running {
        max: f32::NEG_INFINITY,
        sum: 0.0,
    });
    for (key, value) in keys.chunks_exact(width).zip(values.chunks_exact(width)) {
        let heads = queries.chunks_exact(width).zip(out.chunks_exact_mut(width));
        for ((query, out), head) in heads.zip(running.iter_mut()) {
            head.add(kernels, kernels.dot(query, key) * factor, value, out);
        }
    }
    for (out, head) in out.chunks_exact_mut(width).zip(running) {
        // Nothing was added to a head that is fully masked, and 0 / 0 is NaN.
        if head.sum != 0.0 {
            for v in out {
                *v /= head.sum;
            }
        }
    }
}

impl Running {
    fn add(&mut self, kernels: &Kernels, score: f32, value: &[f32], out: &mut [f32]) {
        if score == f32::NEG_INFINITY {
            // `-inf - max` would be NaN while every score so far is masked.
            return;
        }
        if score > self.max {
            // 0 for the first score, when nothing is in `out` yet.
            let keep = expf(self.max - score);
            self.max = score;
            self.sum *= keep;
            scale(keep, out);
        }
        // 1 for a new maximum, and NaN when that is `+inf`.
        let weight = expf(score - self.max);
        self.sum += weight;
        kernels.axpy(weight, value, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scalar::softmax;

    /// The kernel under test with both tables, which have to give the same bits.
    #[track_caller]
    fn attend(
        queries: &[f32],
        keys: &[f32],
        values: &[f32],
        factor: f32,
        running: &mut [Running],
        out: &mut [f32],
    ) {
        let (scalar, simd) = (Kernels::scalar(), Kernels::detected());
        let (mut state, mut want) = (running.to_vec(), out.to_vec());
        super::attend(scalar, queries, keys, values, factor, &mut state, &mut want);
        super::attend(simd, queries, keys, values, factor, running, out);
        for (got, want) in out.iter().zip(&want) {
            let same = got.to_bits() == want.to_bits() || got.is_nan() && want.is_nan();
            assert!(same, "{got:e}, scalar {want:e}");
        }
    }

    /// Deterministic values in about `[-2, 2]`, others for each seed.
    fn values(n: usize, seed: u32) -> Vec<f32> {
        (0..n as u32)
            .map(|i| {
                let x = (i + 1 + seed * 10_007).wrapping_mul(2_654_435_761);
                (x >> 8) as f32 / (1u32 << 22) as f32 - 2.0
            })
            .collect()
    }

    /// One query head of width 1, so that the scores are the keys.
    fn one(scores: &[f32], values: &[f32]) -> f32 {
        let mut out = [7.0];
        attend(
            &[1.0],
            scores,
            values,
            1.0,
            &mut [Running::default()],
            &mut out,
        );
        out[0]
    }

    /// The error may be 1e-6 of the largest value, which bounds the result.
    #[test]
    fn attend_matches_f64() {
        for width in [1, 7, 12, 33, 128] {
            for n in [1, 2, 17, 100] {
                let (q, k) = (values(2 * width, 1), values(n * width, 2));
                let v = values(n * width, 3);
                let factor = 1.0 / (width as f32).sqrt();
                let mut out = values(2 * width, 4);
                attend(&q, &k, &v, factor, &mut [Running::default(); 2], &mut out);
                for (q, out) in q.chunks_exact(width).zip(out.chunks_exact(width)) {
                    let weights: Vec<f64> = k
                        .chunks_exact(width)
                        .map(|k| {
                            let dot: f64 = q
                                .iter()
                                .zip(k)
                                .map(|(q, k)| f64::from(*q) * f64::from(*k))
                                .sum();
                            (dot * f64::from(factor)).exp()
                        })
                        .collect();
                    let sum: f64 = weights.iter().sum();
                    for (i, &got) in out.iter().enumerate() {
                        let rows = weights.iter().zip(v.chunks_exact(width));
                        let want: f64 = rows.map(|(w, v)| w * f64::from(v[i])).sum::<f64>() / sum;
                        let err = (f64::from(got) - want).abs();
                        assert!(err <= 2e-6, "{width} x {n}: got {got}, want {want}");
                    }
                }
            }
        }
    }

    /// Each score is a new maximum, or none is, at any height.
    #[test]
    fn rising_and_falling_scores_match_the_softmax() {
        let v = values(500, 3);
        for step in [0.01f32, -0.01, 0.5, -0.5] {
            for start in [0.0f32, 1000.0, -1000.0] {
                let scores: Vec<f32> = (0..500).map(|i| start + step * i as f32).collect();
                let mut probs = scores.clone();
                softmax(&mut probs);
                let want: f32 = probs.iter().zip(&v).map(|(p, v)| p * v).sum();
                let got = one(&scores, &v);
                assert!(
                    (got - want).abs() <= 1e-5,
                    "{step} from {start}: {got} {want}"
                );
            }
        }
    }

    #[test]
    fn a_masked_score_adds_nothing_wherever_it_is() {
        let (scores, v) = ([0.5, -1.0, 2.0], [3.0, 4.0, 5.0]);
        let want = one(&scores, &v);
        for at in 0..=3 {
            let (mut scores, mut v) = (scores.to_vec(), v.to_vec());
            scores.insert(at, f32::NEG_INFINITY);
            v.insert(at, 1e9);
            assert_eq!(one(&scores, &v).to_bits(), want.to_bits(), "at {at}");
        }
    }

    #[test]
    fn a_fully_masked_head_is_zero() {
        for n in [0, 1, 2, 17] {
            let scores: Vec<f32> = (0..n).map(|_| f32::NEG_INFINITY).collect();
            assert_eq!(one(&scores, &values(n, 3)), 0.0, "{n}");
        }
    }

    #[test]
    fn nan_and_infinity_are_not_hidden() {
        for bad in [f32::NAN, f32::INFINITY] {
            for at in 0..3 {
                for rest in [1.0, f32::NEG_INFINITY] {
                    let mut scores = [rest; 3];
                    scores[at] = bad;
                    let got = one(&scores, &[1.0; 3]);
                    assert!(got.is_nan(), "{scores:?}: {got}");
                }
            }
        }
    }

    /// Heads that share one pass do not touch each other, and neither does what
    /// the buffers held before.
    #[test]
    fn heads_that_share_a_pass_have_the_bits_of_one_alone() {
        let (width, n) = (12, 9);
        let (q, k, v) = (
            values(3 * width, 1),
            values(n * width, 2),
            values(n * width, 3),
        );
        let mut all = values(3 * width, 4);
        let mut running = [Running { max: 9.0, sum: 9.0 }; 3];
        attend(&q, &k, &v, 0.3, &mut running, &mut all);
        for h in 0..3 {
            let head = h * width..(h + 1) * width;
            let mut alone = [0.0; 12];
            attend(
                &q[head.clone()],
                &k,
                &v,
                0.3,
                &mut [Running::default()],
                &mut alone,
            );
            let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&all[head]), bits(&alone), "head {h}");
        }
    }

    #[test]
    fn scale_touches_every_element() {
        for n in [0, 1, 7, 33] {
            let mut y = values(n, 2);
            let want: Vec<f32> = y.iter().map(|y| y * 3.0).collect();
            scale(3.0, &mut y);
            assert_eq!(y, want);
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
        fn run(q: usize, k: usize, v: usize, heads: usize, out: usize) {
            let mut running = [Running::default(); 4];
            let mut buffer = [0.0; 8];
            attend(
                &[0.0; 8][..q],
                &[0.0; 8][..k],
                &[0.0; 8][..v],
                1.0,
                &mut running[..heads],
                &mut buffer[..out],
            );
        }
        run(4, 6, 6, 2, 4);
        rejects("attend: no queries", || run(0, 0, 0, 1, 0));
        rejects("attend: the queries", || run(4, 4, 4, 0, 4));
        rejects("attend: the queries", || run(4, 4, 4, 3, 4));
        rejects("attend: output", || run(4, 4, 4, 2, 3));
        rejects("attend: value", || run(4, 4, 2, 2, 4));
        rejects("attend: the keys", || run(4, 5, 5, 2, 4));
    }
}
