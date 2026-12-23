//! The pass on Q8_0 matrices. The kernels have their own tests. These check
//! what each matrix is applied to, that a matrix stays in blocks, and that an
//! activation Q8_0 cannot hold does not give a number.

use std::collections::HashMap;

use gguf::{GgmlType, Gguf};
use kernels::BlockQ8_0;
use kernels::scalar::{dequantize_row, quantize_row_q8_0, rms_norm, vec_dot_q8_0_q8_0};

use crate::matrix::{Matrix, QUANTISED};
use crate::qwen3_tests::tiny_qwen3::tiny_qwen3;
use crate::tests::tiny_model::{self, TinyModel};
use crate::tests::{ids, q8_0, with_some_matrices};
use crate::{Activation, Model};

const N_LAYER: usize = tiny_model::N_LAYER as usize;

/// The file with the matrices that `pick` names in Q8_0.
fn file(tiny: &TinyModel, pick: impl Fn(&str) -> bool) -> Vec<u8> {
    with_some_matrices(tiny, pick, GgmlType::Q8_0, q8_0)
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn logits(model: &Model, ids: &[u32]) -> Vec<f32> {
    model.forward(ids, |_| ()).unwrap()
}

/// `w` applied to each row of `n_in` values, one weight row at a time.
#[expect(clippy::disallowed_methods, reason = "the test sets the size")]
fn product(w: &[BlockQ8_0], x: &[f32], n_in: usize) -> Vec<f32> {
    let mut out = Vec::new();
    for x in x.chunks_exact(n_in) {
        let zero = BlockQ8_0 {
            d: [0; 2],
            qs: [0; 32],
        };
        let mut blocks = vec![zero; n_in / 32];
        quantize_row_q8_0(x, &mut blocks);
        let rows = w.chunks_exact(n_in / 32);
        out.extend(rows.map(|row| vec_dot_q8_0_q8_0(n_in, row, &blocks)));
    }
    out
}

/// Every product of the pass is that of the matrix with its name and the
/// activation it belongs to. The model is tied, so its embedding is both looked
/// up by row and the output matrix.
#[test]
fn every_q8_0_matrix_is_applied_to_its_own_activation() {
    let file = file(&tiny_qwen3(), |_| true);
    let gguf = Gguf::parse(&file).unwrap();
    let model = Model::load(&file).unwrap();
    let ids = ids(17);
    let mut seen = HashMap::new();
    let logits = model.forward(&ids, |a: Activation| {
        let key = (a.name, a.layer);
        assert!(seen.insert(key, a.data.to_vec()).is_none(), "{key:?} twice");
    });
    seen.insert(("logits", None), logits.unwrap());

    let check = |weight: &str, x: &str, y: &str, layer: Option<usize>, n_in: usize| {
        let blocks = gguf.tensor_blocks(weight).unwrap();
        let find = |name: &str| &seen.iter().find(|(k, _)| **k == (name, layer)).unwrap().1[..];
        let want = product(blocks, find(x), n_in);
        assert_eq!(bits(find(y)), bits(&want), "{weight}");
    };
    for i in 0..N_LAYER {
        for (part, x, y, n_in) in [
            ("attn_q", "attn_norm", "Qcur_proj", 64),
            ("attn_k", "attn_norm", "Kcur_proj", 64),
            ("attn_v", "attn_norm", "Vcur", 64),
            ("attn_output", "kqv_out", "attn_out", 96),
            ("ffn_up", "ffn_norm", "ffn_up", 64),
            ("ffn_gate", "ffn_norm", "ffn_gate", 64),
            ("ffn_down", "ffn_swiglu", "ffn_out", 160),
        ] {
            check(&format!("blk.{i}.{part}.weight"), x, y, Some(i), n_in);
        }
    }
    let embedding = "token_embd.weight";
    check(embedding, "result_norm", "logits", None, 64);

    let bytes = gguf.tensor_bytes(embedding).unwrap();
    let norm = gguf.tensor_bytes("blk.0.attn_norm.weight").unwrap();
    let (mut row, mut weight, mut want) = ([0.0; 64], [0.0; 64], [0.0; 64]);
    dequantize_row(0, norm, &mut weight).unwrap();
    let got = seen[&("attn_norm", Some(0))].as_chunks::<64>().0;
    for (&id, got) in ids.iter().zip(got) {
        let bytes = &bytes[id as usize * 68..][..68];
        dequantize_row(8, bytes, &mut row).unwrap();
        rms_norm(&row, &weight, model.config().rms_eps, &mut want);
        assert_eq!(bits(got), bits(&want), "token {id}");
    }
}

/// One for Q, K and V, one for the attention output, one for gate and up, one
/// for down, and one for the logits.
#[test]
fn an_activation_is_quantised_once_for_all_its_matrices() {
    let count = |pick: &dyn Fn(&str) -> bool| {
        let model = Model::load(&file(&TinyModel::new(), pick)).unwrap();
        QUANTISED.set(0);
        logits(&model, &ids(17));
        QUANTISED.get()
    };
    assert_eq!(count(&|_| true), 4 * N_LAYER + 1);
    // Only for a matrix that needs it, whichever of the group that is.
    assert_eq!(count(&|_| false), 0);
    assert_eq!(count(&|name| name == "token_embd.weight"), 0);
    assert_eq!(count(&|name| name == "blk.1.attn_v.weight"), 1);
    let last_two = |name: &str| name.ends_with("attn_v.weight") || name.ends_with("attn_k.weight");
    assert_eq!(count(&last_two), N_LAYER);
}

#[test]
fn a_q8_0_matrix_stays_in_its_blocks() {
    let model = Model::load(&file(&tiny_qwen3(), |_| true)).unwrap();
    assert!(model.config().tied_output && model.output.is_none());
    let mut matrices = Vec::from([&model.token_embd]);
    for l in &model.layers {
        matrices.extend([&l.attn_q, &l.attn_k, &l.attn_v, &l.attn_output]);
        matrices.extend([&l.ffn_gate, &l.ffn_up, &l.ffn_down]);
    }
    let decoded = matrices.iter().position(|m| matches!(m, Matrix::F32(_)));
    assert_eq!(decoded, None);
    assert!(model.runs_q8_0());

    // An embedding that is only looked up is not applied. This model is untied.
    for (name, runs) in [
        ("blk.2.ffn_down.weight", true),
        ("output.weight", true),
        ("token_embd.weight", false),
    ] {
        let model = Model::load(&file(&TinyModel::new(), |n| n == name)).unwrap();
        assert!(!model.config().tied_output);
        assert_eq!(model.runs_q8_0(), runs, "{name}");
    }
    let none = Model::load(&TinyModel::new().to_gguf()).unwrap();
    assert!(!none.runs_q8_0());
}

/// Quantising changes the result a little, not a lot and not by nothing.
#[test]
fn q8_0_matrices_give_nearly_the_result_of_f32() {
    let tiny = TinyModel::new();
    let f32 = logits(&Model::load(&tiny.to_gguf()).unwrap(), &ids(17));
    let q8_0 = logits(&Model::load(&file(&tiny, |_| true)).unwrap(), &ids(17));
    let nmse = bench::compare::compare(&f32, &q8_0).nmse;
    assert!((1e-7..1e-3).contains(&nmse), "{nmse:e}");
}

/// A NaN in the embedding of one token. The positions before it are untouched,
/// and none from there on has a number.
#[test]
fn a_nan_activation_gives_nan_from_its_position_on() {
    let mut tiny = TinyModel::new();
    assert_eq!(tiny.weights[0].name, "token_embd.weight");
    tiny.weights[0].data[7 * 64 + 13] = f32::NAN;
    let not_embedding = |name: &str| name != "token_embd.weight";
    let model = Model::load(&file(&tiny, not_embedding)).unwrap();
    let got = logits(&model, &[3, 4, 7, 5, 6]);
    let before = logits(&model, &[3, 4]);
    assert!(before.iter().all(|v| v.is_finite()));
    assert_eq!(bits(&got[..200]), bits(&before));
    assert!(got[200..].iter().all(|v| v.is_nan()));
}

/// Values of about 1e9 fit in `f32`, but not the scale they need in `f16`.
#[test]
fn an_activation_too_large_for_q8_0_gives_nan() {
    let mut tiny = TinyModel::new();
    for w in &mut tiny.weights {
        if w.name == "blk.1.attn_v.weight" {
            w.data.iter_mut().for_each(|v| *v *= 1e9);
        }
    }
    let f32 = logits(&Model::load(&tiny.to_gguf()).unwrap(), &ids(17));
    assert!(f32.iter().all(|v| v.is_finite()));
    let output = |name: &str| name == "blk.1.attn_output.weight";
    let q8_0 = logits(&Model::load(&file(&tiny, output)).unwrap(), &ids(17));
    assert!(q8_0.iter().all(|v| v.is_nan()));
}

/// Each position has its own scales, so a later token changes nothing.
#[test]
fn a_prefix_has_the_same_bits_alone_in_q8_0() {
    let model = Model::load(&file(&tiny_qwen3(), |_| true)).unwrap();
    let ids = ids(17);
    let all = bits(&logits(&model, &ids));
    for n in [1, 8, 16] {
        let prefix = bits(&logits(&model, &ids[..n]));
        assert_eq!(prefix, all[..n * model.n_vocab()], "{n}");
    }
}
