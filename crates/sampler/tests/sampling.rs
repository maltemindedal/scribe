//! What a request sees: reproducible draws, the greedy limits, the mask and
//! the errors.

#![allow(
    clippy::unwrap_used,
    reason = "test code: a failed unwrap is the test failing"
)]

use sampler::{Error, MAX_PENALTY_LAST_N, Params, Sampler};

const N_VOCAB: usize = 500;

/// One row of distinct logits in [-10, 10) for each step.
fn rows(n: usize) -> Vec<Vec<f32>> {
    let mut state = 1_u32;
    let mut next = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 8) as f32 / (1 << 24) as f32 * 20.0 - 10.0
    };
    (0..n)
        .map(|_| (0..N_VOCAB).map(|_| next()).collect())
        .collect()
}

fn best(logits: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &logit) in logits.iter().enumerate() {
        if logit > logits[best] {
            best = i;
        }
    }
    best as u32
}

fn sequence(params: &Params, rows: &[Vec<f32>]) -> Vec<u32> {
    let mut sampler = Sampler::new(N_VOCAB, &[], params.clone()).unwrap();
    rows.iter().map(|r| sampler.sample(r).unwrap()).collect()
}

fn everything(seed: u64) -> Params {
    Params {
        logit_bias: vec![(7, 1.5), (8, -1.5)],
        repeat_penalty: 1.1,
        frequency_penalty: 0.1,
        presence_penalty: 0.1,
        penalty_last_n: 16,
        top_k: 100,
        top_p: 0.95,
        min_p: 0.01,
        temperature: 1.2,
        seed,
    }
}

#[test]
fn same_seed_gives_the_same_sequence() {
    let rows = rows(200);
    let first = sequence(&everything(42), &rows);
    assert_eq!(first, sequence(&everything(42), &rows));
    assert_ne!(first, sequence(&everything(43), &rows));
}

/// llama.cpp #3537: requests that share a sampler change each other's output.
#[test]
fn interleaved_requests_do_not_affect_each_other() {
    let rows = rows(100);
    let mut a = Sampler::new(N_VOCAB, &[], everything(1)).unwrap();
    let mut b = Sampler::new(N_VOCAB, &[], everything(2)).unwrap();
    let mut got = (Vec::new(), Vec::new());
    for row in &rows {
        got.0.push(a.sample(row).unwrap());
        got.1.push(b.sample(row).unwrap());
    }
    assert_eq!(got.0, sequence(&everything(1), &rows));
    assert_eq!(got.1, sequence(&everything(2), &rows));
}

#[test]
fn the_greedy_limits_equal_argmax() {
    let rows = rows(200);
    let argmax: Vec<u32> = rows.iter().map(|r| best(r)).collect();
    let warm = Params {
        temperature: 1.5,
        ..Params::default()
    };
    // The control: without a limit, this temperature leaves the argmax.
    assert_ne!(sequence(&warm, &rows), argmax);

    assert_eq!(sequence(&Params::default(), &rows), argmax, "default");
    let top_k = Params {
        top_k: 1,
        ..warm.clone()
    };
    assert_eq!(sequence(&top_k, &rows), argmax, "top_k = 1");
    for top_p in [0.0, f32::MIN_POSITIVE, 1e-3] {
        let params = Params {
            top_p,
            ..warm.clone()
        };
        assert_eq!(sequence(&params, &rows), argmax, "top_p = {top_p}");
    }
    for temperature in [0.0, f32::MIN_POSITIVE, 1e-30, 1e-6] {
        let params = Params {
            temperature,
            ..warm.clone()
        };
        assert_eq!(sequence(&params, &rows), argmax, "t = {temperature}");
    }
}

#[test]
fn a_sampled_token_is_penalized_next_time() {
    let params = Params {
        presence_penalty: 2.0,
        ..Params::default()
    };
    let mut sampler = Sampler::new(3, &[], params.clone()).unwrap();
    let logits = [3.0, 2.0, 0.0];
    assert_eq!(sampler.sample(&logits), Ok(0));
    assert_eq!(sampler.sample(&logits), Ok(1));

    let mut prompted = Sampler::new(3, &[], params).unwrap();
    prompted.accept(0).unwrap();
    assert_eq!(prompted.sample(&logits), Ok(1));
}

#[test]
fn a_masked_id_is_never_sampled() {
    let never = [1, 3];
    for temperature in [0.0, 1.0, f32::MAX] {
        let params = Params {
            logit_bias: vec![(1, 1e30), (3, 50.0), (1, 1e30)],
            // Below 1 and below 0, these reward a repeated token.
            repeat_penalty: 0.5,
            frequency_penalty: -10.0,
            temperature,
            ..Params::default()
        };
        let mut sampler = Sampler::new(5, &never, params.clone()).unwrap();
        // The control: without the mask, the bias wins.
        let mut unmasked = Sampler::new(5, &[], params).unwrap();
        sampler.accept(1).unwrap();
        let mut masked_ids = 0;
        for _ in 0..200 {
            let id = sampler.sample(&[0.0; 5]).unwrap();
            assert!(!never.contains(&id), "{id} at t = {temperature}");
            masked_ids += usize::from(never.contains(&unmasked.sample(&[0.0; 5]).unwrap()));
        }
        assert!(masked_ids > 0);
    }
}

#[test]
fn minus_infinity_means_impossible() {
    let logits = [f32::NEG_INFINITY, -5.0, f32::NEG_INFINITY];
    for temperature in [0.0, 1.0] {
        let params = Params {
            temperature,
            ..Params::default()
        };
        let mut sampler = Sampler::new(3, &[], params).unwrap();
        assert_eq!(sampler.sample(&logits), Ok(1));
    }
}

#[test]
#[expect(clippy::disallowed_methods, reason = "the test sets the size")]
fn unusable_logits_are_errors() {
    let new = |never: &[u32], params| Sampler::new(3, never, params).unwrap();
    for temperature in [0.0, 1.0] {
        let params = Params {
            temperature,
            ..Params::default()
        };
        let mut sampler = new(&[], params.clone());
        for actual in [0, 2, 4] {
            assert_eq!(
                sampler.sample(&vec![0.0; actual]),
                Err(Error::LogitCount {
                    expected: 3,
                    actual
                })
            );
        }
        for bad in [f32::NAN, -f32::NAN, f32::INFINITY] {
            let invalid = Err(Error::InvalidLogit { id: 1 });
            assert_eq!(sampler.sample(&[0.0, bad, 0.0]), invalid);
            // Also under the mask: the forward pass is broken.
            let mut masked = new(&[1], params.clone());
            assert_eq!(masked.sample(&[0.0, bad, 0.0]), invalid);
        }
        assert_eq!(
            sampler.sample(&[f32::NEG_INFINITY; 3]),
            Err(Error::NoCandidates)
        );
        let mut masked = new(&[0, 1, 2], params.clone());
        assert_eq!(masked.sample(&[0.0; 3]), Err(Error::NoCandidates));
        let mut banned = new(
            &[0],
            Params {
                logit_bias: vec![(1, f32::NEG_INFINITY), (2, f32::NEG_INFINITY)],
                ..params
            },
        );
        assert_eq!(banned.sample(&[0.0; 3]), Err(Error::NoCandidates));
    }
}

#[test]
fn a_logit_that_overflows_is_an_error() {
    let overflow = Err(Error::InvalidLogit { id: 1 });
    let logits = [0.0, f32::MAX, 0.0];
    let params = Params {
        logit_bias: vec![(1, f32::MAX)],
        ..Params::default()
    };
    assert_eq!(
        Sampler::new(3, &[], params).unwrap().sample(&logits),
        overflow
    );
    let params = Params {
        repeat_penalty: 1e-30,
        ..Params::default()
    };
    let mut sampler = Sampler::new(3, &[], params).unwrap();
    sampler.accept(1).unwrap();
    assert_eq!(sampler.sample(&logits), overflow);
}

/// A failed call draws nothing and records nothing.
#[test]
fn an_error_leaves_the_request_unchanged() {
    let rows = rows(20);
    let mut sampler = Sampler::new(N_VOCAB, &[], everything(9)).unwrap();
    let mut got = Vec::new();
    for row in &rows {
        assert!(sampler.sample(&[]).is_err());
        assert!(sampler.sample(&[f32::NAN; N_VOCAB]).is_err());
        assert!(sampler.sample(&[f32::NEG_INFINITY; N_VOCAB]).is_err());
        assert!(sampler.accept(N_VOCAB as u32).is_err());
        got.push(sampler.sample(row).unwrap());
    }
    assert_eq!(got, sequence(&everything(9), &rows));
}

/// Each case changes one field of a valid request.
#[test]
fn invalid_parameters_are_errors() {
    fn check(name: &'static str, bad: &[f32], good: &[f32], set: impl Fn(&mut Params, f32)) {
        let new = |value| {
            let mut params = Params::default();
            set(&mut params, value);
            Sampler::new(10, &[], params).map(|_| ())
        };
        for &value in bad {
            match new(value) {
                Err(Error::InvalidParameter { name: n, value: v }) => {
                    assert_eq!((n, v.to_bits()), (name, value.to_bits()));
                }
                other => panic!("{name} = {value}: {other:?}"),
            }
        }
        for &value in good {
            assert_eq!(new(value), Ok(()), "{name} = {value}");
        }
    }
    const NAN: f32 = f32::NAN;
    const INF: f32 = f32::INFINITY;

    check(
        "temperature",
        &[NAN, INF, -INF, -0.1],
        &[0.0, 2.0, f32::MAX],
        |p, v| {
            p.temperature = v;
        },
    );
    check("top_p", &[NAN, INF, -0.1, 1.1], &[0.0, 0.5, 1.0], |p, v| {
        p.top_p = v
    });
    check("min_p", &[NAN, INF, -0.1, 1.1], &[0.0, 0.5, 1.0], |p, v| {
        p.min_p = v
    });
    check(
        "repeat_penalty",
        &[NAN, INF, 0.0, -1.0],
        &[0.5, 1.0, 2.0],
        |p, v| {
            p.repeat_penalty = v;
        },
    );
    check(
        "frequency_penalty",
        &[NAN, INF, -INF],
        &[-2.0, 0.0, 2.0],
        |p, v| {
            p.frequency_penalty = v;
        },
    );
    check(
        "presence_penalty",
        &[NAN, INF, -INF],
        &[-2.0, 0.0, 2.0],
        |p, v| {
            p.presence_penalty = v;
        },
    );
    check("logit_bias", &[NAN, INF], &[-INF, -100.0, 100.0], |p, v| {
        p.logit_bias = vec![(1, v)];
    });
}

#[test]
fn invalid_sizes_and_ids_are_errors() {
    let new = |n_vocab, never: &[u32], params| Sampler::new(n_vocab, never, params).map(|_| ());
    for n_vocab in [0, usize::MAX] {
        assert_eq!(
            new(n_vocab, &[], Params::default()),
            Err(Error::VocabSize(n_vocab))
        );
    }
    let last_n = |penalty_last_n| Params {
        repeat_penalty: 1.1,
        penalty_last_n,
        ..Params::default()
    };
    assert_eq!(new(10, &[], last_n(MAX_PENALTY_LAST_N)), Ok(()));
    for n in [MAX_PENALTY_LAST_N + 1, usize::MAX] {
        assert_eq!(new(10, &[], last_n(n)), Err(Error::PenaltyLastN(n)));
    }

    let outside = |id| Error::TokenOutOfRange { id, n_vocab: 10 };
    let bias = |id| Params {
        logit_bias: vec![(id, 1.0)],
        ..Params::default()
    };
    assert_eq!(new(10, &[9], bias(9)), Ok(()));
    assert_eq!(new(10, &[], bias(10)), Err(outside(10)));
    assert_eq!(new(10, &[0, 10], Params::default()), Err(outside(10)));
    // With and without a history to put it in.
    for params in [Params::default(), last_n(4), last_n(0)] {
        let mut sampler = Sampler::new(10, &[], params).unwrap();
        assert_eq!(sampler.accept(9), Ok(()));
        assert_eq!(sampler.accept(10), Err(outside(10)));
        assert_eq!(sampler.accept(u32::MAX), Err(outside(u32::MAX)));
    }
}
