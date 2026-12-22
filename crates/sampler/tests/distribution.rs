//! Chi-square tests of the draw against analytic distributions.
//!
//! The seeds are fixed, so a result never changes from run to run. A correct
//! sampler exceeds the critical value for 1 seed in 1000. Every case also
//! tests the same draws against a wrong distribution, which must fail.

#![allow(
    clippy::unwrap_used,
    reason = "test code: a failed unwrap is the test failing"
)]

use sampler::{Params, Sampler};

/// At temperature 1, in order of probability: token 0 has 0.4197, 4 has
/// 0.2546, 1 has 0.1544, 5 has 0.0936, 2 has 0.0568 and 3 has 0.0209.
const LOGITS: [f32; 6] = [2.0, 1.0, 0.0, -1.0, 1.5, 0.5];
const DRAWS: u32 = 200_000;

/// The upper 0.001 quantile of chi-square for 1 to 5 degrees of freedom.
const CRITICAL: [f64; 5] = [10.828, 13.816, 16.266, 18.467, 20.515];

/// A softmax over the tokens in `ids` and no others.
struct Expected<'a> {
    ids: &'a [usize],
    temperature: f64,
}

fn counts(params: Params) -> [u32; 6] {
    let mut sampler = Sampler::new(LOGITS.len(), &[], params).unwrap();
    let mut counts = [0; 6];
    for _ in 0..DRAWS {
        counts[sampler.sample(&LOGITS).unwrap() as usize] += 1;
    }
    counts
}

/// The chi-square statistic, and whether it is below the critical value. A
/// draw that the distribution rules out makes the statistic infinite.
fn chi_square(counts: &[u32; 6], expected: &Expected) -> (f64, bool) {
    let weight = |id: usize| (f64::from(LOGITS[id]) / expected.temperature).exp();
    let total: f64 = expected.ids.iter().map(|&id| weight(id)).sum();
    let mut statistic = 0.0;
    for (id, &count) in counts.iter().enumerate() {
        if expected.ids.contains(&id) {
            let mean = f64::from(DRAWS) * weight(id) / total;
            statistic += (f64::from(count) - mean).powi(2) / mean;
        } else if count > 0 {
            statistic = f64::INFINITY;
        }
    }
    (statistic, statistic < CRITICAL[expected.ids.len() - 2])
}

fn check(params: Params, right: Expected, wrong: Expected) {
    let counts = counts(params);
    let (statistic, fits) = chi_square(&counts, &right);
    assert!(fits, "chi-square {statistic} for {counts:?}");
    let (statistic, fits) = chi_square(&counts, &wrong);
    assert!(!fits, "the control fits: {statistic} for {counts:?}");
}

const ALL: &[usize] = &[0, 1, 2, 3, 4, 5];

/// The control is a temperature that is 5% too high.
#[test]
fn temperature_alone() {
    for (seed, temperature) in [(1, 0.5), (2, 1.0), (3, 2.0)] {
        let params = Params {
            temperature,
            seed,
            ..Params::default()
        };
        let temperature = f64::from(temperature);
        let right = Expected {
            ids: ALL,
            temperature,
        };
        let wrong = Expected {
            ids: ALL,
            temperature: temperature * 1.05,
        };
        check(params, right, wrong);
    }
}

/// The control keeps one token too many.
#[test]
fn top_k_then_temperature() {
    let params = Params {
        top_k: 3,
        temperature: 1.5,
        seed: 4,
        ..Params::default()
    };
    let right = Expected {
        ids: &[0, 4, 1],
        temperature: 1.5,
    };
    let wrong = Expected {
        ids: &[0, 4, 1, 5],
        temperature: 1.5,
    };
    check(params, right, wrong);
}

/// At temperature 1, the best four reach 0.92 and the best three 0.83. The
/// control applies the temperature first, where the best three reach 0.93.
#[test]
fn top_p_then_temperature() {
    let params = Params {
        top_p: 0.9,
        temperature: 0.6,
        seed: 5,
        ..Params::default()
    };
    let right = Expected {
        ids: &[0, 4, 1, 5],
        temperature: 0.6,
    };
    let wrong = Expected {
        ids: &[0, 4, 1],
        temperature: 0.6,
    };
    check(params, right, wrong);
}

/// At temperature 1, token 5 has 0.22 of the highest probability and token 2
/// has 0.14. The control applies the temperature first, where token 3 has
/// 0.22 and all six stay.
#[test]
fn min_p_then_temperature() {
    let params = Params {
        min_p: 0.2,
        temperature: 2.0,
        seed: 6,
        ..Params::default()
    };
    let right = Expected {
        ids: &[0, 4, 1, 5],
        temperature: 2.0,
    };
    let wrong = Expected {
        ids: ALL,
        temperature: 2.0,
    };
    check(params, right, wrong);
}

/// top-k leaves five tokens, whose best four then reach 0.94. min-p drops
/// token 5 at 0.22 of the highest. The control leaves min-p out.
#[test]
fn every_truncation_then_temperature() {
    let params = Params {
        top_k: 5,
        top_p: 0.93,
        min_p: 0.3,
        temperature: 1.3,
        seed: 7,
        ..Params::default()
    };
    let right = Expected {
        ids: &[0, 4, 1],
        temperature: 1.3,
    };
    let wrong = Expected {
        ids: &[0, 4, 1, 5],
        temperature: 1.3,
    };
    check(params, right, wrong);
}
