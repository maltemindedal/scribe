//! The pass with the kernels of this CPU against the pass with the scalar ones.
//!
//! The kernels give the same bits, so the results have to be equal, which is
//! stricter than the bounds in `docs/numerics.md` for `f32` and for Q8_0.

use gguf::GgmlType;
use kernels::testing::{Calls, count_calls};
use kernels::{Isa, Kernels};

use crate::forward::kv_head;
use crate::qwen3_tests::tiny_qwen3::tiny_qwen3;
use crate::tests::tiny_model::TinyModel;
use crate::tests::{bits, ids, q8_0, traced, with_some_matrices};
use crate::{Activation, Limits, Model, OutputRows, Session};

/// The bits of one result, and which one it is.
type Bits = (&'static str, Option<usize>, Vec<u32>);

fn results(model: &Model, n: usize) -> Vec<Bits> {
    let mut results = Vec::new();
    let logits = traced(model, &ids(n), kv_head, |a: Activation| {
        assert!(a.data.iter().all(|v| v.is_finite()), "{}", a.name);
        results.push((a.name, a.layer, bits(a.data)));
    });
    results.push(("logits", None, bits(&logits)));
    results
}

/// The first result that differs.
fn first_difference(a: &[Bits], b: &[Bits]) -> Option<(&'static str, Option<usize>)> {
    assert_eq!(a.len(), b.len());
    let mut pairs = a.iter().zip(b);
    pairs.find(|(a, b)| a != b).map(|(a, _)| (a.0, a.1))
}

fn with(kernels: &'static Kernels, file: &[u8]) -> Model {
    let mut model = Model::load(file).unwrap();
    model.set_kernels(kernels);
    model
}

/// Both RoPE pairings, with QK-norm and without, on `f32` and on Q8_0.
#[test]
fn simd_kernels_give_every_result_the_scalar_bits() {
    let (scalar, detected) = (Kernels::scalar(), Kernels::detected());
    assert_ne!(detected.isa(), Isa::Scalar, "there is nothing to compare");
    for tiny in [TinyModel::new(), tiny_qwen3()] {
        for file in [
            tiny.to_gguf(),
            with_some_matrices(&tiny, |_| true, GgmlType::Q8_0, q8_0),
        ] {
            let (want, got) = (with(scalar, &file), with(detected, &file));
            assert_eq!(want.runs_q8_0(), got.runs_q8_0());
            for n in [1, 17] {
                let (want, got) = (results(&want, n), results(&got, n));
                assert_eq!(first_difference(&want, &got), None);
            }
        }
    }
}

/// The tables give the same bits, so only the number of calls shows that the
/// pass uses the table of the model everywhere, and that the comparisons of two
/// tables compare two. The second call finds the first one in the cache.
#[test]
fn the_pass_calls_the_kernels_of_the_model() {
    for tiny in [TinyModel::new(), tiny_qwen3()] {
        for q8_0_matrices in [false, true] {
            let file = with_some_matrices(&tiny, |_| q8_0_matrices, GgmlType::Q8_0, q8_0);
            let ids = ids(17);
            let n = ids.len();
            let chunks = [&ids[..5], &ids[5..]];
            let mut want = Calls::default();
            let calls = count_calls(|kernels| {
                let model = with(kernels, &file);
                let c = &model.config;
                let layers = model.layers.len();
                // Q and K of one layer, each row in heads.
                let heads = n * (c.n_head + c.n_head_kv);
                let qk_norms = if model.layers[0].qk_norm.is_some() {
                    heads
                } else {
                    0
                };
                // A query head reads the positions up to its own.
                let scores = c.n_head * n * (n + 1) / 2;
                want = Calls {
                    swiglu: chunks.len() * layers,
                    rms_norm: layers * (2 * n + qk_norms) + n,
                    rope: layers * heads,
                    // One for each weight, and two residuals in each call.
                    axpy: layers * (scores + chunks.len() * 2),
                    dot: layers * scores,
                    // Seven matrices in a layer and the output, on each row.
                    matvec: if q8_0_matrices {
                        0
                    } else {
                        n * (7 * layers + 1)
                    },
                    others: 0,
                };
                let limits = Limits {
                    logit_rows: n,
                    ..Limits::default()
                };
                let mut session = Session::new(&model, &limits).unwrap();
                for chunk in chunks {
                    let pos0 = session.len();
                    session.forward(chunk, pos0, OutputRows::All).unwrap();
                }
            });
            assert_eq!(calls, want, "Q8_0: {q8_0_matrices}");
        }
    }
}

/// The comparison of two tables sees the smallest change of one weight.
#[test]
fn a_weight_changed_in_its_last_bit_changes_the_results() {
    let mut tiny = TinyModel::new();
    let want = results(&with(Kernels::detected(), &tiny.to_gguf()), 17);
    let norm = "blk.1.ffn_norm.weight";
    let w = tiny.weights.iter_mut().find(|w| w.name == norm).unwrap();
    w.data[0] = w.data[0].next_up();
    let got = results(&with(Kernels::detected(), &tiny.to_gguf()), 17);
    assert_eq!(first_difference(&want, &got), Some(("ffn_norm", Some(1))));
}

#[test]
fn a_loaded_model_uses_the_active_kernels() {
    let model = Model::load(&TinyModel::new().to_gguf()).unwrap();
    assert_eq!(model.kernels().isa(), Kernels::active().isa());
}
