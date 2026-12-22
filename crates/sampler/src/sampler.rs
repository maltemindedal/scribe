//! One request's parameters and state.

use std::collections::VecDeque;

use crate::candidates::{Candidate, argmax, draw, min_p, top_k, top_p};
use crate::error::Error;
use crate::rng::SplitMix64;

/// The most tokens the penalties can look back over. It bounds the memory
/// that one request's `penalty_last_n` can ask for.
pub const MAX_PENALTY_LAST_N: usize = 1 << 20;

/// What a request asks for. The fields are in the order of the chain.
///
/// The default is greedy, with every other stage off.
#[derive(Clone, Debug, PartialEq)]
pub struct Params {
    /// Added to the logits of these ids. Entries for one id add up. -infinity
    /// bans an id. NaN and +infinity are errors, and so is a sum that reaches
    /// +infinity on the way.
    pub logit_bias: Vec<(u32, f32)>,
    /// Divides the positive and multiplies the other logits of recent tokens,
    /// once per token. Finite and above 0. 1 is off.
    pub repeat_penalty: f32,
    /// Subtracted once per recent occurrence of a token. Finite. 0 is off.
    pub frequency_penalty: f32,
    /// Subtracted once from every recent token. Finite. 0 is off.
    pub presence_penalty: f32,
    /// How many of the last tokens are recent, at most
    /// [`MAX_PENALTY_LAST_N`]. 0 turns the three penalties off.
    pub penalty_last_n: usize,
    /// Keeps the `top_k` best tokens. 0 is off.
    pub top_k: usize,
    /// Keeps the best tokens up to and including the one whose cumulative
    /// probability reaches `top_p`. In `[0, 1]`. 1 is off.
    pub top_p: f32,
    /// Keeps the tokens with at least `min_p` times the highest probability.
    /// In `[0, 1]`. 0 is off.
    pub min_p: f32,
    /// Divides the logits of the tokens that are left. Finite and not
    /// negative. 0 is greedy.
    pub temperature: f32,
    /// Every value is valid.
    pub seed: u64,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            logit_bias: Vec::new(),
            repeat_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            penalty_last_n: 64,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            temperature: 0.0,
            seed: 0,
        }
    }
}

impl Params {
    fn validate(&self, n_vocab: usize) -> Result<(), Error> {
        let probability = 0.0..=1.0;
        let in_range = [
            (
                "repeat_penalty",
                self.repeat_penalty,
                self.repeat_penalty.is_finite() && self.repeat_penalty > 0.0,
            ),
            (
                "frequency_penalty",
                self.frequency_penalty,
                self.frequency_penalty.is_finite(),
            ),
            (
                "presence_penalty",
                self.presence_penalty,
                self.presence_penalty.is_finite(),
            ),
            ("top_p", self.top_p, probability.contains(&self.top_p)),
            ("min_p", self.min_p, probability.contains(&self.min_p)),
            (
                "temperature",
                self.temperature,
                self.temperature.is_finite() && self.temperature >= 0.0,
            ),
        ];
        for (name, value, ok) in in_range {
            if !ok {
                return Err(Error::InvalidParameter { name, value });
            }
        }
        if self.penalty_last_n > MAX_PENALTY_LAST_N {
            return Err(Error::PenaltyLastN(self.penalty_last_n));
        }
        for &(id, value) in &self.logit_bias {
            check_id(id, n_vocab)?;
            if is_invalid(value) {
                return Err(Error::InvalidParameter {
                    name: "logit_bias",
                    value,
                });
            }
        }
        Ok(())
    }

    fn penalizes(&self) -> bool {
        self.penalty_last_n > 0
            && (self.repeat_penalty != 1.0
                || self.frequency_penalty != 0.0
                || self.presence_penalty != 0.0)
    }

    /// The best token survives every stage, so either of these decides alone.
    fn is_greedy(&self) -> bool {
        self.temperature == 0.0 || self.top_k == 1
    }
}

fn is_invalid(logit: f32) -> bool {
    logit.is_nan() || logit == f32::INFINITY
}

fn check_id(id: u32, n_vocab: usize) -> Result<(), Error> {
    if (id as usize) < n_vocab {
        Ok(())
    } else {
        Err(Error::TokenOutOfRange { id, n_vocab })
    }
}

/// Picks the next token of one request.
///
/// It owns the request's random number generator and token history. Give each
/// request its own. It is not `Clone`: a copy would repeat the same draws, and
/// its buffers would lose their spare capacity.
///
/// ```
/// use sampler::{Params, Sampler};
///
/// let params = Params { temperature: 0.8, top_k: 2, seed: 7, ..Params::default() };
/// // Token 3 is padding and must never be sampled.
/// let mut sampler = Sampler::new(4, &[3], params)?;
/// sampler.accept(1)?; // a prompt token
/// let id = sampler.sample(&[0.5, 2.0, 1.0, 9.0])?;
/// assert!(id == 1 || id == 2);
/// # Ok::<(), sampler::Error>(())
/// ```
#[derive(Debug)]
pub struct Sampler {
    params: Params,
    never_sample: Vec<u32>,
    n_vocab: usize,
    rng: SplitMix64,
    /// The last `penalty_last_n` tokens, oldest first. Empty when no penalty
    /// is on.
    recent: VecDeque<u32>,
    /// How often each id is in `recent`. Empty when no penalty is on.
    counts: Vec<u32>,
    /// Scratch space for one token, sized for the whole vocabulary.
    candidates: Vec<Candidate>,
}

impl Sampler {
    /// Allocates everything that [`sample`](Self::sample) needs.
    ///
    /// The ids in `never_sample` are never returned, whatever `params` says.
    /// They are for vocabulary rows that are not tokens, such as Qwen3's
    /// `[PAD…]` rows.
    pub fn new(n_vocab: usize, never_sample: &[u32], params: Params) -> Result<Self, Error> {
        let end = match u32::try_from(n_vocab) {
            Ok(end) if end > 0 => end,
            _ => return Err(Error::VocabSize(n_vocab)),
        };
        params.validate(n_vocab)?;
        for &id in never_sample {
            check_id(id, n_vocab)?;
        }

        let (recent, counts) = if params.penalizes() {
            #[expect(
                clippy::disallowed_methods,
                reason = "`candidates` has n_vocab larger entries anyway"
            )]
            let counts = vec![0; n_vocab];
            (VecDeque::with_capacity(params.penalty_last_n), counts)
        } else {
            (VecDeque::new(), Vec::new())
        };
        Ok(Self {
            rng: SplitMix64::new(params.seed),
            params,
            never_sample: never_sample.to_vec(),
            n_vocab,
            recent,
            counts,
            candidates: (0..end).map(|id| Candidate { id, logit: 0.0 }).collect(),
        })
    }

    /// Records a token that did not come from [`sample`](Self::sample), such
    /// as a prompt token, so that the penalties see it. A masked id is fine.
    pub fn accept(&mut self, id: u32) -> Result<(), Error> {
        check_id(id, self.n_vocab)?;
        if !self.params.penalizes() {
            return Ok(());
        }
        // Drop the oldest first, so that `recent` never outgrows its capacity.
        if self.recent.len() == self.params.penalty_last_n
            && let Some(oldest) = self.recent.pop_front()
            && let Some(count) = self.counts.get_mut(oldest as usize)
        {
            *count -= 1;
        }
        self.recent.push_back(id);
        if let Some(count) = self.counts.get_mut(id as usize) {
            *count += 1;
        }
        Ok(())
    }

    /// Picks a token from one row of logits and records it.
    ///
    /// A logit of -infinity means that the token is impossible. A NaN or
    /// +infinity is an error at any id, masked or not. After an error the
    /// generator and the history are as they were.
    ///
    /// Equal logits rank by the lower id. Every token that is not greedy takes
    /// one step of the generator.
    pub fn sample(&mut self, logits: &[f32]) -> Result<u32, Error> {
        self.load(logits)?;
        let id = if self.params.is_greedy() {
            argmax(&self.candidates)
        } else {
            self.truncate();
            draw(
                &self.candidates,
                self.params.temperature,
                self.rng.next_f64(),
            )
        };
        let id = id.ok_or(Error::NoCandidates)?;
        self.accept(id)?;
        Ok(id)
    }

    /// Fills `candidates` with the logits after bias, penalties and mask,
    /// without the impossible tokens.
    fn load(&mut self, logits: &[f32]) -> Result<(), Error> {
        if logits.len() != self.n_vocab {
            return Err(Error::LogitCount {
                expected: self.n_vocab,
                actual: logits.len(),
            });
        }
        self.candidates.clear();
        for (id, &logit) in (0..).zip(logits) {
            if is_invalid(logit) {
                return Err(Error::InvalidLogit { id });
            }
            self.candidates.push(Candidate { id, logit });
        }

        for &(id, bias) in &self.params.logit_bias {
            if let Some(c) = self.candidates.get_mut(id as usize) {
                c.logit += bias;
            }
        }
        // `counts` is empty when no penalty is on.
        for (c, &count) in self.candidates.iter_mut().zip(&self.counts) {
            if count > 0 {
                if c.logit <= 0.0 {
                    c.logit *= self.params.repeat_penalty;
                } else {
                    c.logit /= self.params.repeat_penalty;
                }
                c.logit -=
                    count as f32 * self.params.frequency_penalty + self.params.presence_penalty;
            }
        }
        // After everything that can raise a logit.
        for &id in &self.never_sample {
            if let Some(c) = self.candidates.get_mut(id as usize) {
                c.logit = f32::NEG_INFINITY;
            }
        }

        if let Some(c) = self.candidates.iter().find(|c| is_invalid(c.logit)) {
            return Err(Error::InvalidLogit { id: c.id });
        }
        self.candidates.retain(|c| c.logit != f32::NEG_INFINITY);
        if self.candidates.is_empty() {
            return Err(Error::NoCandidates);
        }
        Ok(())
    }

    fn truncate(&mut self) {
        top_k(&mut self.candidates, self.params.top_k);
        top_p(&mut self.candidates, self.params.top_p);
        min_p(&mut self.candidates, self.params.min_p);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The logits after bias, penalties and mask, for the ids that are left.
    fn adjusted(params: Params, history: &[u32], logits: &[f32]) -> Vec<(u32, f32)> {
        let mut sampler = Sampler::new(logits.len(), &[], params).unwrap();
        for &id in history {
            sampler.accept(id).unwrap();
        }
        sampler.load(logits).unwrap();
        pairs(&sampler)
    }

    fn pairs(sampler: &Sampler) -> Vec<(u32, f32)> {
        sampler.candidates.iter().map(|c| (c.id, c.logit)).collect()
    }

    /// The ids that a draw at temperature `params.temperature` can return.
    fn kept(params: Params, history: &[u32], logits: &[f32]) -> Vec<u32> {
        let mut sampler = Sampler::new(logits.len(), &[], params).unwrap();
        for &id in history {
            sampler.accept(id).unwrap();
        }
        sampler.load(logits).unwrap();
        sampler.truncate();
        let mut ids: Vec<u32> = sampler.candidates.iter().map(|c| c.id).collect();
        ids.sort_unstable();
        ids
    }

    fn ln(probabilities: &[f32]) -> Vec<f32> {
        probabilities.iter().map(|p| p.ln()).collect()
    }

    #[test]
    fn repeat_penalty_divides_positive_and_multiplies_negative_logits() {
        let params = Params {
            repeat_penalty: 2.0,
            ..Params::default()
        };
        // Once, however often the token occurs.
        assert_eq!(
            adjusted(params, &[0, 1, 1, 2], &[4.0, -3.0, 0.0, 4.0, -3.0]),
            [(0, 2.0), (1, -6.0), (2, 0.0), (3, 4.0), (4, -3.0)]
        );
    }

    #[test]
    fn frequency_penalty_counts_and_presence_penalty_does_not() {
        let params = Params {
            frequency_penalty: 0.5,
            presence_penalty: 0.25,
            ..Params::default()
        };
        assert_eq!(
            adjusted(params, &[1, 2, 1, 1], &[4.0, 4.0, 4.0]),
            [(0, 4.0), (1, 4.0 - 3.0 * 0.5 - 0.25), (2, 4.0 - 0.5 - 0.25)]
        );
    }

    /// 4 / 2 - (2 * 0.5 + 0.25) and -1 * 2 - (1 * 0.5 + 0.25).
    #[test]
    fn repeat_penalty_comes_before_the_subtraction() {
        let params = Params {
            repeat_penalty: 2.0,
            frequency_penalty: 0.5,
            presence_penalty: 0.25,
            ..Params::default()
        };
        assert_eq!(
            adjusted(params, &[0, 1, 0], &[4.0, -1.0, 1.0]),
            [(0, 0.75), (1, -2.75), (2, 1.0)]
        );
    }

    #[test]
    fn penalties_forget_tokens_outside_the_window() {
        let params = |penalty_last_n| Params {
            frequency_penalty: 1.0,
            penalty_last_n,
            ..Params::default()
        };
        let history = [0, 0, 1, 0, 2];
        for (last_n, expected) in [
            (0, [9.0, 9.0, 9.0]),
            (1, [9.0, 9.0, 8.0]),
            (3, [8.0, 8.0, 8.0]),
            (4, [7.0, 8.0, 8.0]),
            (64, [6.0, 8.0, 8.0]),
        ] {
            let got = adjusted(params(last_n), &history, &[9.0; 3]);
            let got: Vec<f32> = got.iter().map(|&(_, logit)| logit).collect();
            assert_eq!(got, expected, "last_n = {last_n}");
        }
    }

    /// (1 + 3) / 2 = 2. The other order gives 1 / 2 + 3 = 3.5.
    #[test]
    fn bias_comes_before_penalties() {
        let params = Params {
            logit_bias: vec![(0, 3.0)],
            repeat_penalty: 2.0,
            ..Params::default()
        };
        assert_eq!(adjusted(params, &[0], &[1.0, 1.0]), [(0, 2.0), (1, 1.0)]);
    }

    #[test]
    fn biases_for_one_id_add_up_and_minus_infinity_bans_it() {
        let params = Params {
            logit_bias: vec![(0, 1.0), (0, 0.5), (1, f32::NEG_INFINITY), (1, 100.0)],
            ..Params::default()
        };
        assert_eq!(adjusted(params, &[], &[1.0; 3]), [(0, 2.5), (2, 1.0)]);
    }

    /// Token 0 is the best before the penalty and the third after it.
    #[test]
    fn penalties_come_before_top_k() {
        let params = Params {
            presence_penalty: 3.0,
            top_k: 2,
            ..Params::default()
        };
        assert_eq!(kept(params, &[0], &[4.0, 3.0, 2.0]), [1, 2]);
    }

    /// Among the best two, token 0 has 4/7, which reaches 0.5 alone. Over all
    /// four it has 0.4, and top-p first would keep two.
    #[test]
    fn top_k_comes_before_top_p() {
        let params = Params {
            top_k: 2,
            top_p: 0.5,
            ..Params::default()
        };
        assert_eq!(kept(params, &[], &ln(&[0.4, 0.3, 0.2, 0.1])), [0]);
    }

    /// min-p first would leave 0.4 and 0.3, where token 0 reaches 0.5 alone.
    #[test]
    fn top_p_comes_before_min_p() {
        let params = Params {
            top_p: 0.5,
            min_p: 0.6,
            ..Params::default()
        };
        assert_eq!(kept(params, &[], &ln(&[0.4, 0.3, 0.2, 0.1])), [0, 1]);
    }

    /// A temperature of 4 flattens 0.7, 0.2, 0.1 to about 0.42, 0.31, 0.26. If
    /// it came first, top-p would keep two and min-p all three.
    #[test]
    fn temperature_comes_after_truncation() {
        let params = Params {
            temperature: 4.0,
            ..Params::default()
        };
        let logits = ln(&[0.7, 0.2, 0.1]);
        let top_p = Params {
            top_p: 0.6,
            ..params.clone()
        };
        assert_eq!(kept(top_p, &[], &logits), [0]);
        let min_p = Params {
            min_p: 0.5,
            ..params
        };
        assert_eq!(kept(min_p, &[], &logits), [0]);
    }

    /// The buffers keep their address and capacity. This shows that they are
    /// not regrown. It does not show that no temporary is allocated and freed;
    /// that takes a counting global allocator, which needs `unsafe`.
    #[test]
    fn buffers_do_not_move_or_grow() {
        let n_vocab = 1000;
        let logits: Vec<f32> = (0..n_vocab)
            .map(|i| (i * 7919 % 997) as f32 * 0.01)
            .collect();
        let params = Params {
            logit_bias: vec![(3, 1.0)],
            repeat_penalty: 1.1,
            penalty_last_n: 100,
            top_k: 900,
            top_p: 0.999,
            min_p: 1e-6,
            temperature: 1.5,
            ..Params::default()
        };
        let mut sampler = Sampler::new(n_vocab, &[5], params).unwrap();
        let buffers = |s: &Sampler| {
            (
                (s.candidates.as_ptr(), s.candidates.capacity()),
                (s.counts.as_ptr(), s.counts.capacity()),
                s.recent.capacity(),
            )
        };
        let before = buffers(&sampler);
        assert!(sampler.candidates.capacity() >= n_vocab);
        assert!(sampler.recent.capacity() >= 100);
        for _ in 0..300 {
            sampler.sample(&logits).unwrap();
        }
        assert_eq!(sampler.recent.len(), 100);
        assert_eq!(buffers(&sampler), before);
    }

    /// No sort: the candidates stay in id order. No draw: the generator is
    /// where it started.
    #[test]
    fn greedy_neither_sorts_nor_draws() {
        let logits = [1.0, 3.0, 2.0];
        for params in [
            Params::default(),
            Params {
                top_p: 0.9,
                ..Params::default()
            },
            Params {
                temperature: 1.0,
                top_k: 1,
                ..Params::default()
            },
        ] {
            let mut sampler = Sampler::new(3, &[], params).unwrap();
            assert_eq!(sampler.sample(&logits), Ok(1));
            assert_eq!(pairs(&sampler), [(0, 1.0), (1, 3.0), (2, 2.0)]);
            assert_eq!(sampler.rng, SplitMix64::new(0));
        }
    }
}
