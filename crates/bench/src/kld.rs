//! KL divergence between two sets of logits, as llama.cpp's
//! `llama-perplexity --kl-divergence` reports it: per position
//! `KL(P_ref || P_test)` over the softmax of each row, then the mean, plus
//! the share of positions whose arg-max token agrees.

/// Summary over all positions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KldStats {
    pub positions: usize,
    pub mean_kld: f64,
    pub max_kld: f64,
    /// Percentage of positions where both arg-max tokens are the same.
    pub same_top_pct: f64,
}

/// Input that [`kld`] refuses, because a KLD over it is undefined or would say
/// nothing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum KldError {
    ZeroVocab,
    /// The two sides hold different numbers of logits.
    Length {
        reference: usize,
        test: usize,
    },
    /// The last row is shorter than `n_vocab`.
    PartialRow {
        len: usize,
        n_vocab: usize,
    },
    /// There are no positions to compare.
    Empty,
    /// A logit that is NaN or infinite.
    NonFinite {
        in_reference: bool,
        index: usize,
        value: f32,
    },
}

impl std::fmt::Display for KldError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            KldError::ZeroVocab => write!(f, "kld: the vocabulary size is zero"),
            KldError::Length { reference, test } => write!(
                f,
                "kld: the reference has {reference} logits and the test {test}"
            ),
            KldError::PartialRow { len, n_vocab } => {
                write!(f, "kld: {len} logits are not whole rows of {n_vocab}")
            }
            KldError::Empty => write!(f, "kld: there are no positions to compare"),
            KldError::NonFinite {
                in_reference,
                index,
                value,
            } => {
                let which = if *in_reference { "reference" } else { "test" };
                write!(f, "kld: {which} logit {index} is {value}")
            }
        }
    }
}

impl std::error::Error for KldError {}

/// `reference` and `test` hold `positions` rows of `n_vocab` logits each, with
/// at least one position. Every logit must be finite.
pub fn kld(reference: &[f32], test: &[f32], n_vocab: usize) -> Result<KldStats, KldError> {
    if n_vocab == 0 {
        return Err(KldError::ZeroVocab);
    }
    if reference.len() != test.len() {
        return Err(KldError::Length {
            reference: reference.len(),
            test: test.len(),
        });
    }
    if !reference.len().is_multiple_of(n_vocab) {
        return Err(KldError::PartialRow {
            len: reference.len(),
            n_vocab,
        });
    }
    if reference.is_empty() {
        return Err(KldError::Empty);
    }
    for (in_reference, values) in [(true, reference), (false, test)] {
        if let Some(index) = values.iter().position(|v| !v.is_finite()) {
            return Err(KldError::NonFinite {
                in_reference,
                index,
                value: values[index],
            });
        }
    }
    let positions = reference.len() / n_vocab;
    let (mut sum, mut max, mut same) = (0.0f64, 0.0f64, 0usize);
    for (r, t) in reference
        .chunks_exact(n_vocab)
        .zip(test.chunks_exact(n_vocab))
    {
        let lr = log_softmax(r);
        let lt = log_softmax(t);
        let k: f64 = lr.iter().zip(&lt).map(|(a, b)| a.exp() * (a - b)).sum();
        // Rounding can give a tiny negative value for identical rows. The
        // inputs are finite, so `k` is too.
        let k = if k < 0.0 { 0.0 } else { k };
        sum += k;
        max = crate::nan_max(max, k);
        if argmax(r) == argmax(t) {
            same += 1;
        }
    }
    Ok(KldStats {
        positions,
        mean_kld: sum / positions as f64,
        max_kld: max,
        same_top_pct: 100.0 * same as f64 / positions as f64,
    })
}

/// Every term stays relative to the row's largest logit. Adding that logit back
/// to the log of the sum would round the sum away in a row of large logits.
fn log_softmax(row: &[f32]) -> Vec<f64> {
    let max = row
        .iter()
        .fold(f64::NEG_INFINITY, |m, &v| crate::nan_max(m, f64::from(v)));
    let shifted: Vec<f64> = row.iter().map(|&v| f64::from(v) - max).collect();
    let log_sum = shifted.iter().map(|v| v.exp()).sum::<f64>().ln();
    shifted.iter().map(|v| v - log_sum).collect()
}

/// The first index of the largest value by `f32::total_cmp`, so a NaN is
/// ordered rather than skipped (`kld` rejects NaN before it gets here). On a
/// near-tie the winner can flip under tiny noise, which is why same-top is a
/// percentage and not a hard requirement.
pub(crate) fn argmax(row: &[f32]) -> usize {
    let mut best = 0;
    for (i, v) in row.iter().enumerate() {
        if v.total_cmp(&row[best]).is_gt() {
            best = i;
        }
    }
    best
}

/// A deterministic relative perturbation, `v * (1 + rel * s)` with `s` a
/// pseudo-random sign per element. The comparison self-tests use it to show
/// the checks can fail.
pub fn perturb(values: &[f32], rel: f32) -> Vec<f32> {
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    values
        .iter()
        .map(|&v| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let sign = if state & 1 == 0 { 1.0 } else { -1.0 };
            v * (1.0 + rel * sign)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::argmax;

    #[test]
    fn argmax_does_not_skip_nan() {
        // `>` is false against NaN, so the old loop returned 0 for both rows.
        assert_eq!(argmax(&[1.0, f32::NAN, 2.0]), 1);
        assert_eq!(argmax(&[f32::NAN, 5.0]), 0);
        assert_eq!(argmax(&[1.0, 3.0, 3.0]), 1, "first of a tie");
    }
}
