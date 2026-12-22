//! The stages that narrow the candidates, and the draw.
//!
//! Written against `src/llama-sampler.cpp` at the llama.cpp revision in
//! `tools/llama.cpp/PIN`. Every function works in place and needs a list
//! without NaN or +infinity.

use std::cmp::Ordering;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Candidate {
    pub(crate) id: u32,
    pub(crate) logit: f32,
}

/// Best first: higher logit, then lower id. llama.cpp's `std::sort` leaves the
/// order of a tie open, which would make the draw depend on the sort.
fn best_first(a: &Candidate, b: &Candidate) -> Ordering {
    // Not `total_cmp`, which puts 0.0 above -0.0.
    b.logit
        .partial_cmp(&a.logit)
        .unwrap_or(Ordering::Equal)
        .then(a.id.cmp(&b.id))
}

/// Moves the best `n` candidates to the front and sorts them.
fn sort_best(candidates: &mut [Candidate], n: usize) {
    if n < candidates.len() {
        candidates.select_nth_unstable_by(n, best_first);
    }
    if let Some(best) = candidates.get_mut(..n) {
        best.sort_unstable_by(best_first);
    }
}

fn max_logit(candidates: &[Candidate]) -> f32 {
    candidates.iter().fold(
        f32::NEG_INFINITY,
        |max, c| if c.logit > max { c.logit } else { max },
    )
}

pub(crate) fn argmax(candidates: &[Candidate]) -> Option<u32> {
    candidates
        .iter()
        .min_by(|a, b| best_first(a, b))
        .map(|c| c.id)
}

/// Keeps the `k` best candidates. 0 turns the stage off.
pub(crate) fn top_k(candidates: &mut Vec<Candidate>, k: usize) {
    if k == 0 || k >= candidates.len() {
        return;
    }
    sort_best(candidates, k);
    candidates.truncate(k);
}

/// Keeps the best candidates up to and including the one whose cumulative
/// probability reaches `p`, so at least one. Probabilities are over the
/// candidates that are left, before the temperature. 1 turns the stage off.
pub(crate) fn top_p(candidates: &mut Vec<Candidate>, p: f32) {
    if p >= 1.0 {
        return;
    }
    // `f32` sums in the current order, as in llama.cpp.
    let max = max_logit(candidates);
    let total: f32 = candidates.iter().map(|c| (c.logit - max).exp()).sum();

    // p is usually reached within a few tokens of a large vocabulary.
    let mut sorted = 0;
    let mut chunk = 256;
    let mut cumulative = 0.0;
    while let Some(rest) = candidates.get_mut(sorted..).filter(|r| !r.is_empty()) {
        let n = chunk.min(rest.len());
        sort_best(rest, n);
        for (i, c) in rest.iter().take(n).enumerate() {
            cumulative += (c.logit - max).exp() / total;
            if cumulative >= p {
                candidates.truncate(sorted + i + 1);
                return;
            }
        }
        sorted += n;
        chunk *= 4;
    }
}

/// Keeps the candidates with at least `p` times the highest probability.
/// 0 turns the stage off.
pub(crate) fn min_p(candidates: &mut Vec<Candidate>, p: f32) {
    if p <= 0.0 {
        return;
    }
    let threshold = max_logit(candidates) + p.ln();
    candidates.retain(|c| c.logit >= threshold);
}

/// Applies the temperature and returns the token that owns `unit`, a point in
/// `[0, 1)`.
///
/// A token owns the half-open interval that ends at its cumulative
/// probability. A token whose probability is 0 owns nothing, even at `unit` 0.
pub(crate) fn draw(candidates: &[Candidate], temperature: f32, unit: f64) -> Option<u32> {
    // The maximum is subtracted first, so that a tiny temperature gives
    // exp(0) and exp(-inf) and never inf - inf.
    let max = max_logit(candidates);
    let weight = |c: &Candidate| f64::from(((c.logit - max) / temperature).exp());
    let target = unit * candidates.iter().map(weight).sum::<f64>();

    // `unit` is at most 1 - 2^-53, so `target` rounds to less than the total
    // and only an empty list ends without a token.
    let mut cumulative = 0.0;
    candidates
        .iter()
        .find(|c| {
            cumulative += weight(c);
            cumulative > target
        })
        .map(|c| c.id)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn from_logits(logits: &[f32]) -> Vec<Candidate> {
        (0..)
            .zip(logits)
            .map(|(id, &logit)| Candidate { id, logit })
            .collect()
    }

    fn ids(candidates: &[Candidate]) -> Vec<u32> {
        candidates.iter().map(|c| c.id).collect()
    }

    fn after(stage: impl Fn(&mut Vec<Candidate>), logits: &[f32]) -> Vec<u32> {
        let mut candidates = from_logits(logits);
        stage(&mut candidates);
        ids(&candidates)
    }

    /// The input of the vectors in llama.cpp's `tests/test-sampling.cpp`.
    fn reference() -> [f32; 4] {
        [0.1_f32.ln(), 0.2_f32.ln(), 0.3_f32.ln(), 0.4_f32.ln()]
    }

    #[test]
    fn top_k_matches_llama_cpp() {
        for (k, kept) in [(1, vec![3]), (3, vec![3, 2, 1]), (0, vec![0, 1, 2, 3])] {
            assert_eq!(after(|c| top_k(c, k), &reference()), kept, "k = {k}");
        }
    }

    #[test]
    fn top_k_above_the_count_keeps_everything() {
        for k in [4, 5, usize::MAX] {
            assert_eq!(
                after(|c| top_k(c, k), &reference()),
                [0, 1, 2, 3],
                "k = {k}"
            );
        }
    }

    #[test]
    fn top_k_breaks_a_tie_at_the_cut_by_the_lower_id() {
        assert_eq!(after(|c| top_k(c, 2), &[1.0, 2.0, 1.0, 1.0]), [1, 0]);
        // Zeros of both signs are equal.
        assert_eq!(after(|c| top_k(c, 1), &[-0.0, 0.0]), [0]);
    }

    #[test]
    fn top_p_matches_llama_cpp() {
        for (p, kept) in [
            (0.0, vec![3]),
            // 0.7 there, which is a rounding tie with 0.4 + 0.3.
            (0.69, vec![3, 2]),
            (0.8, vec![3, 2, 1]),
            (1.0, vec![0, 1, 2, 3]),
        ] {
            assert_eq!(after(|c| top_p(c, p), &reference()), kept, "p = {p}");
        }
    }

    /// Four equal logits give an exact 0.25 each, so 0.5 is reached exactly.
    #[test]
    fn top_p_stops_at_the_token_that_reaches_p() {
        assert_eq!(after(|c| top_p(c, 0.5), &[0.0; 4]), [0, 1]);
        assert_eq!(after(|c| top_p(c, 0.500_001), &[0.0; 4]), [0, 1, 2]);
    }

    /// top-p sorts 256 candidates, then 1024 more, then 4096 more.
    #[test]
    fn top_p_does_not_depend_on_the_sorted_chunks() {
        // 4096 equal logits: each has probability 2^-12 exactly.
        for (p, kept) in [(0.0625, 256), (0.125, 512), (0.5, 2048), (0.75, 3072)] {
            let expected: Vec<u32> = (0..kept).collect();
            assert_eq!(after(|c| top_p(c, p), &[0.0; 4096]), expected, "p = {p}");
        }
        // Rising logits: the kept ids are the last ones, best first.
        let rising: Vec<f32> = (0..4096).map(|i| i as f32 * 1e-6).collect();
        let kept = after(|c| top_p(c, 0.5), &rising);
        let expected: Vec<u32> = (0..4096).rev().take(kept.len()).collect();
        assert_eq!(kept, expected);
        assert!((2000..2048).contains(&kept.len()), "{}", kept.len());
    }

    #[test]
    fn min_p_matches_llama_cpp() {
        for (p, kept) in [
            (0.0, vec![0, 1, 2, 3]),
            (0.24, vec![0, 1, 2, 3]),
            (0.26, vec![1, 2, 3]),
            (0.49, vec![1, 2, 3]),
            (0.51, vec![2, 3]),
            (0.74, vec![2, 3]),
            (0.76, vec![3]),
            (1.0, vec![3]),
        ] {
            assert_eq!(after(|c| min_p(c, p), &reference()), kept, "p = {p}");
        }
    }

    #[test]
    fn min_p_keeps_a_token_exactly_at_the_threshold() {
        let threshold = 0.5_f32.ln();
        let logits = [threshold, 0.0, threshold.next_down()];
        assert_eq!(after(|c| min_p(c, 0.5), &logits), [0, 1]);
        assert_eq!(after(|c| min_p(c, 1.0), &[2.0, 1.0, 2.0]), [0, 2]);
    }

    #[test]
    fn argmax_takes_the_lowest_id_of_a_tie() {
        assert_eq!(argmax(&from_logits(&[1.0, 3.0, 3.0, 2.0])), Some(1));
        assert_eq!(argmax(&[]), None);
    }

    /// Weights 1, 2, 1 split the unit interval at 0.25 and 0.75.
    #[test]
    fn draw_maps_each_part_of_the_unit_interval_to_its_token() {
        let candidates = from_logits(&[0.0, 2.0_f32.ln(), 0.0]);
        for (unit, id) in [(0.0, 0), (0.24, 0), (0.26, 1), (0.74, 1), (0.76, 2)] {
            assert_eq!(draw(&candidates, 1.0, unit), Some(id), "{unit}");
        }
        let last = 1.0 - f64::EPSILON / 2.0;
        assert_eq!(draw(&candidates, 1.0, last), Some(2));
    }

    /// llama.cpp compares with `>=` and returns the first token here.
    #[test]
    fn draw_never_returns_a_token_without_probability() {
        let candidates = from_logits(&[-1000.0, 0.0, -1000.0]);
        for unit in [0.0, 1.0 - f64::EPSILON / 2.0] {
            assert_eq!(draw(&candidates, 1.0, unit), Some(1), "{unit}");
        }
        assert_eq!(draw(&[], 1.0, 0.5), None);
    }

    /// Dividing these logits by the temperature gives infinities, whose
    /// difference is NaN.
    #[test]
    fn draw_survives_a_temperature_that_overflows_the_logits() {
        let candidates = from_logits(&[10.0, 30.0, -20.0]);
        for temperature in [1e-6, 1e-38, f32::from_bits(1)] {
            assert_eq!(draw(&candidates, temperature, 0.5), Some(1));
        }
        // And a temperature so high that every token is equally likely.
        assert_eq!(draw(&candidates, f32::MAX, 0.0), Some(0));
        assert_eq!(draw(&candidates, f32::MAX, 0.99), Some(2));
    }
}
