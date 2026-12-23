//! A session against a cold run, the memory it may take, and the calls it
//! refuses. The models are generated: 8 query heads of 12 share 4 KV heads, the
//! width of the model is 64, and the context has 128 positions.

use std::panic::{AssertUnwindSafe, catch_unwind};

use bench::compare::compare;
use gguf::{GgmlType, Gguf};
use kernels::Kernels;

use crate::q8_0_tests::file as q8_0_file;
use crate::qwen3_tests::tiny_qwen3::tiny_qwen3;
use crate::recompute::{Attention, recompute};
use crate::tests::tiny_model::{Meta, TinyModel};
use crate::tests::{bits, logits, with_some_matrices};
use crate::{
    Architecture, Budget, Error, ForwardError, Limits, Model, ModelConfig, OutputRows, Session,
    weight_bytes,
};

const N_CTX: usize = 128;
const N_VOCAB: usize = 100;

/// An `f32` logit may differ from the old pass by this much of its size, or by
/// this much where it is below 1 (#25). The most that the ids here give is 0.3
/// of it in `llama` and 0.93 in `qwen3`: the two softmaxes sum in another order.
const RELATIVE: f64 = 1e-5;

/// `n` ids that differ from one position to the next.
fn ids(n: usize) -> Vec<u32> {
    (0..n as u32).map(|i| (i * 37 + 11) % 100).collect()
}

/// The kernels that every property here has to hold for, whatever the
/// environment asks for. A CPU without SIMD kernels has the scalar ones twice,
/// which fails in `kernels_tests`.
fn tables() -> [&'static Kernels; 2] {
    [Kernels::detected(), Kernels::scalar()]
}

/// `llama` and `qwen3`, each in `f32` and in Q8_0, with each of the tables.
fn models() -> Vec<(String, Model)> {
    let (llama, qwen3) = (TinyModel::new(), tiny_qwen3());
    let files = [
        ("llama f32", llama.to_gguf()),
        ("qwen3 f32", qwen3.to_gguf()),
        ("llama q8_0", q8_0_file(&llama, |_| true)),
        ("qwen3 q8_0", q8_0_file(&qwen3, |_| true)),
    ];
    let mut models = Vec::new();
    for kernels in tables() {
        for (name, file) in &files {
            let mut model = Model::load(file).unwrap();
            model.set_kernels(kernels);
            models.push((format!("{name}, {}", kernels.isa().name()), model));
        }
    }
    models
}

fn session<'m>(model: &'m Model, n_batch: usize, logit_rows: usize) -> Session<'m> {
    let limits = Limits {
        n_batch,
        logit_rows,
        ..Limits::default()
    };
    Session::new(model, &limits).unwrap()
}

/// The bits of the logits of the next tokens, one call for each part.
fn run(session: &mut Session, parts: &[&[u32]]) -> Vec<u32> {
    let mut out = Vec::new();
    for part in parts {
        let pos0 = session.len();
        out.extend(bits(session.forward(part, pos0, OutputRows::All).unwrap()));
        assert_eq!(session.len(), pos0 + part.len());
    }
    out
}

#[track_caller]
fn close(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len());
    for (i, (&got, &want)) in got.iter().zip(want).enumerate() {
        let (got, want) = (f64::from(got), f64::from(want));
        let bound = if want.abs() > 1.0 {
            RELATIVE * want.abs()
        } else {
            RELATIVE
        };
        let err = (got - want).abs();
        assert!(err <= bound, "{what}, value {i}: {got}, not {want}");
    }
}

/// A prompt of 17 and 64 steps of one token. The pass without a cache gives the
/// same bits with the same attention, in `f32` too. With its old softmax it is
/// within the bound in `f32`.
#[test]
fn sixty_four_steps_equal_a_full_recompute() {
    let ids = ids(17 + 64);
    for (name, model) in models() {
        let mut session = session(&model, 512, 17);
        let mut got = session
            .forward(&ids[..17], 0, OutputRows::All)
            .unwrap()
            .to_vec();
        for (i, &id) in ids.iter().enumerate().skip(17) {
            let row = session.forward(&[id], i, OutputRows::Last).unwrap();
            assert_eq!(row.len(), N_VOCAB);
            got.extend(row);
        }
        let same = recompute(&model, &ids, Attention::Online);
        assert_eq!(bits(&got), bits(&same), "{name}");
        let old = recompute(&model, &ids, Attention::Rows);
        println!("{name}: {:?} from the old softmax", compare(&old, &got));
        if !model.runs_q8_0() {
            close(&got, &old, &name);
        }
    }
}

/// One recompute gives the logits after every prefix only because no row depends
/// on a later one. Here each prefix is recomputed on its own.
#[test]
fn a_step_equals_the_recompute_of_its_prefix() {
    let ids = ids(40);
    for (name, model) in models() {
        let mut session = session(&model, 512, 1);
        for n in [1, 2, 9, 40] {
            let pos0 = session.len();
            let got = session
                .forward(&ids[pos0..n], pos0, OutputRows::Last)
                .unwrap();
            let want = recompute(&model, &ids[..n], Attention::Online);
            assert_eq!(bits(got), bits(&want[(n - 1) * N_VOCAB..]), "{name}, {n}");
        }
    }
}

/// The caller splits the tokens, or the session does because of its chunk size.
/// The recompute is scalar, so the two tables also agree with each other.
#[test]
fn every_split_gives_the_same_bits() {
    let check = |name: &str, model: &Model| {
        let ids = ids(N_CTX);
        let whole = run(&mut session(model, 512, 512), &[&ids]);
        assert_eq!(whole, bits(&recompute(model, &ids, Attention::Online)));
        for size in [1, 7, 64] {
            let calls: Vec<&[u32]> = ids.chunks(size).collect();
            let by_calls = run(&mut session(model, 512, 512), &calls);
            assert!(by_calls == whole, "{name}: calls of {size}");
        }
        let uneven = [&ids[..5], &ids[5..6], &ids[6..70], &ids[70..]];
        let uneven = run(&mut session(model, 7, 512), &uneven);
        assert!(uneven == whole, "{name}: uneven calls in chunks of 7");
    };
    std::thread::scope(|scope| {
        for (name, model) in models() {
            scope.spawn(move || check(&name, &model));
        }
    });
}

/// More tokens than the default chunk, which takes a longer context.
#[test]
fn chunks_of_512_give_the_bits_of_one_chunk() {
    let mut tiny = tiny_qwen3();
    let context = tiny
        .meta
        .iter_mut()
        .find(|(k, _)| k.ends_with("context_length"));
    context.unwrap().1 = Meta::U32(600);
    let ids = ids(520);
    let check = |file: &[u8], kernels: &'static Kernels| {
        let mut model = Model::load(file).unwrap();
        model.set_kernels(kernels);
        let whole = run(&mut session(&model, 520, 520), &[&ids]);
        let by_chunks = run(&mut session(&model, 512, 520), &[&ids]);
        assert!(by_chunks == whole);
    };
    std::thread::scope(|scope| {
        for kernels in tables() {
            let (tiny, check) = (&tiny, &check);
            scope.spawn(move || check(&tiny.to_gguf(), kernels));
            scope.spawn(move || check(&q8_0_file(tiny, |_| true), kernels));
        }
    });
}

/// The last row of a call, whatever its chunk, and no row.
#[test]
fn only_the_wanted_rows_are_returned() {
    let ids = ids(20);
    let (_, model) = &models()[1];
    let all = logits(model, &ids);
    // Room for more rows does not make the last one more than one.
    for (n_batch, logit_rows) in [(1, 1), (7, 4), (10, 1), (20, 4)] {
        let mut session = session(model, n_batch, logit_rows);
        let mut traced = 0;
        let rows = session
            .forward_traced(&ids[..10], 0, OutputRows::None, |a| {
                traced += usize::from(a.layer.is_none());
            })
            .unwrap();
        assert!(rows.is_empty());
        assert_eq!(traced, 0, "the output matrix ran for nothing");
        let mut ends = Vec::new();
        let last = session
            .forward_traced(&ids[10..], 10, OutputRows::Last, |a| {
                if a.layer.is_none() {
                    ends.push((a.name, a.ne));
                }
            })
            .unwrap();
        assert_eq!(bits(last), bits(&all[19 * N_VOCAB..]), "{n_batch}");
        assert_eq!(
            ends,
            [
                ("result_norm", [64, 1, 1, 1]),
                ("result_output", [100, 1, 1, 1])
            ]
        );
    }
}

/// `call` is refused with `want`, and the next tokens still give the bits of a
/// cold run.
#[track_caller]
fn refuses(
    session: &mut Session,
    past: &[u32],
    want: ForwardError,
    call: impl FnOnce(&mut Session) -> Option<ForwardError>,
) {
    let next = [5, 6, 7];
    assert_eq!(call(session), Some(want));
    assert_eq!(session.len(), past.len(), "{want}");
    let got = run(session, &[&next]);
    let cold = logits(session.model(), &[past, &next].concat());
    assert_eq!(got, bits(&cold[past.len() * N_VOCAB..]), "{want}");
    session.kv_truncate(past.len()).unwrap();
}

#[test]
fn a_refused_call_changes_nothing() {
    let past = ids(20);
    for (_, model) in &models() {
        let mut s = session(model, 7, 4);
        run(&mut s, &past.chunks(4).collect::<Vec<_>>());
        let forward = |tokens: Vec<u32>, pos0: usize, rows: OutputRows| {
            move |s: &mut Session| {
                let checked = s.check(&tokens, pos0, rows).err();
                let got = s.forward(&tokens, pos0, rows).err();
                assert_eq!(got, checked);
                got
            }
        };
        use OutputRows::{All, Last, None};
        refuses(
            &mut s,
            &past,
            ForwardError::NoTokens,
            forward(vec![], 20, Last),
        );
        // A gap, an overlap, a cold start and a position beyond the cache.
        for pos0 in [21, 19, 0, N_CTX, usize::MAX] {
            let want = ForwardError::WrongPosition { pos0, len: 20 };
            refuses(&mut s, &past, want, forward(vec![1], pos0, Last));
        }
        // In the second chunk of the call.
        for id in [100, u32::MAX] {
            let mut tokens = ids(30);
            tokens[10] = id;
            let want = ForwardError::TokenOutOfRange {
                position: 30,
                id,
                n_vocab: N_VOCAB,
            };
            refuses(&mut s, &past, want, forward(tokens, 20, None));
        }
        let want = ForwardError::ContextFull {
            count: 109,
            pos0: 20,
            n_ctx: N_CTX,
        };
        refuses(&mut s, &past, want, forward(ids(109), 20, Last));
        let want = ForwardError::TooManyRows {
            count: 5,
            logit_rows: 4,
        };
        refuses(&mut s, &past, want, forward(ids(5), 20, All));
        let want = ForwardError::TruncatePastEnd { n: 21, len: 20 };
        refuses(&mut s, &past, want, |s| s.kv_truncate(21).err());
    }
}

#[test]
fn the_context_can_be_filled_and_not_exceeded() {
    let (_, model) = &models()[2];
    let ids = ids(N_CTX);
    let cold = logits(model, &ids);
    let full = ForwardError::ContextFull {
        count: 1,
        pos0: N_CTX,
        n_ctx: N_CTX,
    };
    let mut s = session(model, 50, 1);
    assert_eq!(s.n_ctx(), N_CTX);
    let last = s.forward(&ids, 0, OutputRows::Last).unwrap();
    assert_eq!(bits(last), bits(&cold[(N_CTX - 1) * N_VOCAB..]));
    assert_eq!(s.forward(&[1], N_CTX, OutputRows::Last), Err(full));
    assert_eq!(
        full.to_string(),
        "1 tokens from position 128 do not fit the context of 128"
    );
    // One over in a single call, from the start.
    let mut s = session(model, 50, 1);
    let over: Vec<u32> = ids.iter().copied().chain([1]).collect();
    let want = ForwardError::ContextFull {
        count: 129,
        pos0: 0,
        n_ctx: N_CTX,
    };
    assert_eq!(s.forward(&over, 0, OutputRows::Last), Err(want));
    assert!(s.is_empty());

    // The same for a session that is shorter than the model allows.
    let limits = Limits {
        n_ctx: 3,
        ..Limits::default()
    };
    let mut s = Session::new(model, &limits).unwrap();
    s.forward(&ids[..3], 0, OutputRows::None).unwrap();
    assert!(matches!(
        s.forward(&[1], 3, OutputRows::None),
        Err(ForwardError::ContextFull { n_ctx: 3, .. })
    ));
}

/// Other tokens after the cut, so a stale row would show.
#[test]
fn a_truncated_session_continues_as_a_cold_one() {
    let (old, new) = (ids(40), [90, 3, 41, 77, 8]);
    for (name, model) in models() {
        for keep in [0, 1, 23, 39, 40] {
            let mut s = session(&model, 16, 5);
            s.forward(&old, 0, OutputRows::None).unwrap();
            s.kv_truncate(keep).unwrap();
            assert_eq!(s.len(), keep);
            let got = run(&mut s, &[&new[..2], &new[2..]]);
            let cold = logits(&model, &[&old[..keep], &new].concat());
            assert_eq!(got, bits(&cold[keep * N_VOCAB..]), "{name}, {keep}");
        }
    }
}

/// A pass has no way to fail after its checks, so the test panics inside one:
/// in layer 1 of the third chunk. Two chunks are complete and stay.
#[test]
fn an_interrupted_call_keeps_only_whole_chunks() {
    let ids = ids(50);
    for (name, model) in models() {
        let mut s = session(&model, 8, 50);
        let mut chunks = 0;
        let interrupted = catch_unwind(AssertUnwindSafe(|| {
            _ = s.forward_traced(&ids, 0, OutputRows::Last, |a| {
                chunks += usize::from((a.name, a.layer) == ("l_out", Some(1)));
                assert!(chunks < 3, "interrupted on purpose");
            });
        }));
        assert!(interrupted.is_err());
        assert_eq!(s.len(), 16, "{name}");
        let got = run(&mut s, &[&ids[16..]]);
        let cold = logits(&model, &ids);
        assert_eq!(got, bits(&cold[16 * N_VOCAB..]), "{name}");
    }
}

/// Two sequences of one model, one step each in turn.
#[test]
fn sessions_of_one_model_do_not_share_state() {
    let (_, model) = &models()[3];
    let (a, b) = (ids(12), ids(24)[12..].to_vec());
    let (mut one, mut two) = (session(model, 4, 1), session(model, 4, 1));
    let (mut from_one, mut from_two) = (Vec::new(), Vec::new());
    for i in 0..12 {
        from_one.extend(run(&mut one, &[&a[i..=i]]));
        from_two.extend(run(&mut two, &[&b[i..=i]]));
    }
    assert_eq!(from_one, bits(&logits(model, &a)));
    assert_eq!(from_two, bits(&logits(model, &b)));
}

/// The shapes of Qwen3-0.6B.
fn qwen3_0_6b() -> ModelConfig {
    ModelConfig {
        arch: Architecture::Qwen3,
        n_layer: 28,
        n_vocab: 151_936,
        n_embd: 1024,
        n_ff: 3072,
        n_head: 16,
        n_head_kv: 8,
        head_dim: 128,
        n_ctx: 40_960,
        rms_eps: 1e-6,
        rope_freq_base: 1e6,
        rope_pairing: kernels::scalar::RopePairing::Neox,
        has_qk_norm: true,
        has_qkv_bias: false,
        has_rope_freqs: false,
        tied_output: true,
    }
}

/// The figures of #25 for K and V in `f32`.
#[test]
fn the_budget_of_qwen3_has_the_published_sizes() {
    const KIB: u64 = 1024;
    let budget = |n_ctx: usize, n_batch: usize| {
        let limits = Limits {
            n_ctx,
            n_batch,
            max_bytes: 64 << 30,
            ..Limits::default()
        };
        Budget::new(&qwen3_0_6b(), 0, &limits).unwrap()
    };
    assert_eq!(budget(1, 1).cache, 224 * KIB);
    let default = Budget::new(&qwen3_0_6b(), 0, &Limits::default()).unwrap();
    assert_eq!(default.cache, 448 * KIB * KIB);
    assert_eq!(budget(40_960, 512).cache, 35 * KIB * KIB * KIB / 4);
    // More than the model has is not more.
    assert_eq!(budget(usize::MAX, 512), budget(40_960, 512));
    // Per row: 18,432 values and 96 blocks of 34 bytes. Once: 1.5 heads of 128
    // values, and 8 bytes for each of 16 query heads. The issue has "~70 KiB"
    // for one token and "~36 MiB" for a chunk of 512.
    let row = 18_432 * 4 + 96 * 34;
    assert_eq!(budget(1, 1).scratch, row + 768 + 128);
    assert_eq!(default.scratch, 512 * row + 768 + 128);
    assert_eq!(default.logits, 151_936 * 4);

    // The 8.75 GiB alone are over the default limit.
    let limits = Limits {
        n_ctx: 40_960,
        ..Limits::default()
    };
    let refused = Budget::new(&qwen3_0_6b(), 0, &limits);
    assert!(
        matches!(refused, Err(Error::MemoryLimit { .. })),
        "{refused:?}"
    );
}

#[test]
fn a_budget_counts_every_part_and_is_refused_from_one_byte_over() {
    let config = qwen3_0_6b();
    let limits = |max_bytes| Limits {
        n_ctx: 2,
        n_batch: 1,
        logit_rows: 1,
        max_bytes,
        file: 1,
        tokenizer: 20,
        queues: 300,
        headroom: 4000,
    };
    let budget = Budget::new(&config, 50_000, &limits(u64::MAX)).unwrap();
    let total = 1 + 50_000 + 458_752 + budget.scratch + 607_744 + 20 + 300 + 4000;
    assert_eq!(budget.total(), total);
    assert_eq!(
        Budget::new(&config, 50_000, &limits(total)).unwrap(),
        budget
    );

    let e = Budget::new(&config, 50_000, &limits(total - 1)).unwrap_err();
    let want = format!(
        "the limit is {} bytes, and this needs {total} bytes (file 1, weights 50000, \
         KV cache 458752, scratch {}, logits 607744, tokenizer 20, queues 300, headroom 4000)",
        total - 1,
        budget.scratch
    );
    assert_eq!(e.to_string(), want);
}

#[test]
fn a_budget_that_overflows_is_refused() {
    let huge = |change: &dyn Fn(&mut ModelConfig, &mut Limits)| {
        let mut config = qwen3_0_6b();
        let mut limits = Limits {
            max_bytes: u64::MAX,
            ..Limits::default()
        };
        change(&mut config, &mut limits);
        match Budget::new(&config, 1, &limits) {
            Err(Error::MemoryOverflow { part, count }) => (part, count),
            other => panic!("{other:?}"),
        }
    };
    const MAX: usize = usize::MAX;
    // What a file can say about its context.
    let context = huge(&|c, l| (c.n_ctx, l.n_ctx) = (MAX, MAX));
    assert_eq!(context, ("KV cache", MAX));
    let chunk = |c: &mut ModelConfig, l: &mut Limits| {
        (c.n_layer, c.n_head_kv, c.head_dim) = (1, 1, 2);
        (c.n_ctx, l.n_ctx, l.n_batch) = (1 << 58, 1 << 58, 1 << 58);
    };
    assert_eq!(huge(&chunk), ("scratch", 1 << 58));
    assert_eq!(huge(&|c, _| c.n_vocab = MAX), ("logits", 1));
    // The parts fit and their sum does not. In the second case it fits in 64
    // bits, but no allocation can be larger than `isize::MAX`.
    let config = qwen3_0_6b();
    for (queues, total) in [(u64::MAX, u64::MAX), (1 << 63, (1 << 63) + 1)] {
        let limits = Limits {
            max_bytes: u64::MAX,
            queues,
            headroom: 0,
            ..Limits::default()
        };
        let e = Budget::new(&config, 1, &limits).unwrap_err().to_string();
        let limit = format!("the limit is {} bytes, and this needs ", isize::MAX);
        let rest = e.strip_prefix(&limit).unwrap();
        let (bytes, parts) = rest.split_once(" bytes (weights 1, ").unwrap();
        assert!(bytes.parse::<u64>().unwrap() >= total, "{e}");
        assert!(parts.ends_with(&format!("queues {queues})")), "{e}");
    }

    let e = Error::MemoryOverflow {
        part: "KV cache",
        count: 7,
    };
    let want = "the KV cache for 7 positions is larger than any memory";
    assert_eq!(e.to_string(), want);
}

#[test]
fn a_limit_of_zero_is_refused() {
    let (_, model) = &models()[0];
    for name in ["n_ctx", "n_batch", "logit_rows"] {
        let mut limits = Limits::default();
        match name {
            "n_ctx" => limits.n_ctx = 0,
            "n_batch" => limits.n_batch = 0,
            _ => limits.logit_rows = 0,
        }
        let got = Session::new(model, &limits);
        assert!(
            matches!(&got, Err(Error::ZeroLimit(n)) if *n == name),
            "{got:?}"
        );
    }
}

/// The budget is computed from the config, and the buffers are made elsewhere.
#[test]
fn a_session_allocates_what_its_budget_says() {
    for (name, model) in models() {
        for (n_ctx, n_batch, logit_rows) in [(2048, 512, 1), (100, 7, 3), (1, 1, 1)] {
            let limits = Limits {
                n_ctx,
                n_batch,
                logit_rows,
                ..Limits::default()
            };
            let s = Session::new(&model, &limits).unwrap();
            let b = s.budget();
            let want = [b.cache, b.scratch, b.logits].map(|bytes| bytes as usize);
            assert_eq!(s.bytes(), want, "{name}");
            assert_eq!(s.n_ctx(), n_ctx.min(N_CTX));
        }
        // A session over the limit is refused with the bytes of this model.
        let limits = Limits {
            max_bytes: 1,
            ..Limits::default()
        };
        match Session::new(&model, &limits) {
            Err(Error::MemoryLimit { budget, max_bytes }) => {
                assert_eq!((budget.weights, max_bytes), (model.weight_bytes(), 1));
            }
            other => panic!("{other:?}"),
        }
    }
}

#[test]
fn the_header_gives_the_bytes_of_the_loaded_weights() {
    let tiny = TinyModel::new();
    let f16 = |v: &[f32]| v.iter().flat_map(|_| [0, 0x3c]).collect::<Vec<u8>>();
    let some = |name: &str| name.contains("ffn");
    for (file, matrices) in [
        (tiny.to_gguf(), 4.0),
        (tiny_qwen3().to_gguf(), 4.0),
        (q8_0_file(&tiny, |_| true), 34.0 / 32.0),
        (with_some_matrices(&tiny, |_| true, GgmlType::F16, f16), 4.0),
    ] {
        let gguf = Gguf::parse(&file).unwrap();
        let want: f64 = gguf
            .tensors()
            .iter()
            .map(|t| t.n_elements() as f64 * if t.dims().len() == 2 { matrices } else { 4.0 })
            .sum();
        assert_eq!(weight_bytes(&gguf) as f64, want);
        assert_eq!(Model::load(&file).unwrap().weight_bytes() as f64, want);
    }
    let mixed = q8_0_file(&tiny, some);
    let gguf = Gguf::parse(&mixed).unwrap();
    let loaded = Model::load(&mixed).unwrap().weight_bytes();
    assert_eq!(weight_bytes(&gguf), loaded);
}
