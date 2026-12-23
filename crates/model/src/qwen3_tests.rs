//! The forward pass on the generated Qwen3 model against Hugging Face
//! `transformers`, and what each wrong convention does to it.
//!
//! Every convention that fails without a crash is visible in this model. The
//! correct pass is checked at every tensor the reference has, in the order they
//! are computed, so the first miss is where a mistake is made.

use std::path::PathBuf;

use bench::dump::{Dump, Tensor};
use kernels::scalar::RopePairing;

use crate::forward::{KvHead, kv_head};
use crate::matrix::Matrix;
use crate::tests::tiny_model;
use crate::{Activation, Architecture, Error, Model};

#[path = "../../../tools/reference/tiny-qwen3/tiny_qwen3.rs"]
pub(crate) mod tiny_qwen3;

use tiny_qwen3::tiny_qwen3;

/// The bound of #23, which a wrong convention must exceed.
const ACCEPT: f64 = 1e-4;
/// The bound for the correct pass, set after its first run.
const ROUNDING: f64 = 1e-9;

/// One position of one tensor that is not within the bound.
#[derive(Debug, PartialEq)]
struct Miss {
    tensor: String,
    position: usize,
    nmse: f64,
}

fn load() -> Model {
    Model::load(&tiny_qwen3().to_gguf()).unwrap()
}

/// The compiled path can name another worktree that shares the target
/// directory, so use the one Cargo sets for this run.
fn repo_root() -> PathBuf {
    std::env::var_os("CARGO_MANIFEST_DIR")
        .map_or_else(|| env!("CARGO_MANIFEST_DIR").into(), PathBuf::from)
        .join("../..")
}

fn reference(n: usize) -> PathBuf {
    repo_root().join(format!("tools/reference/tiny-qwen3/reference/{n}"))
}

fn ids(n: usize) -> Vec<u32> {
    let text = std::fs::read_to_string(reference(n).join("tokens.txt")).unwrap();
    let ids: Vec<u32> = text
        .split_whitespace()
        .map(|id| id.parse().unwrap())
        .collect();
    assert_eq!(ids.len(), n);
    ids
}

/// Every position of every tensor in the reference, on its own.
fn misses(model: &Model, n: usize, kv_head: KvHead, bound: f64) -> Vec<Miss> {
    let mut seen: Vec<(String, Tensor)> = Vec::new();
    let mut keep = |a: Activation| {
        let name = match a.layer {
            Some(layer) => format!("{}-{layer}", a.name),
            None => a.name.to_owned(),
        };
        let data = a.data.to_vec();
        seen.push((name, Tensor { ne: a.ne, data }));
    };
    let data = model.forward_with(&ids(n), kv_head, &mut keep).unwrap();
    let ne = [model.n_vocab(), n, 1, 1];
    seen.push(("logits".to_owned(), Tensor { ne, data }));

    let reference = Dump::open(reference(n)).unwrap();
    assert_eq!(reference.entries.len(), 20);
    let mut out = Vec::new();
    for entry in &reference.entries {
        let name = &entry.name;
        let want = reference.read(name).unwrap();
        let (_, got) = seen
            .iter()
            .find(|(n, _)| n == name)
            .unwrap_or_else(|| panic!("no `{name}`"));
        assert_eq!(got.ne, want.ne, "shape of `{name}`");
        let width = want.data.len() / n;
        let rows = want.data.chunks_exact(width);
        for (position, (r, t)) in rows.zip(got.data.chunks_exact(width)).enumerate() {
            let nmse = bench::compare::compare(r, t).nmse;
            // A NaN is a miss.
            if nmse.is_nan() || nmse >= bound {
                out.push(Miss {
                    tensor: name.clone(),
                    position,
                    nmse,
                });
            }
        }
    }
    out
}

#[track_caller]
fn first_is(misses: &[Miss], tensor: &str, position: usize) {
    let first = misses.first().expect("the wrong convention passed");
    println!("first fails at {first:?}");
    assert_eq!((first.tensor.as_str(), first.position), (tensor, position));
}

#[test]
fn every_layer_and_the_logits_match_transformers() {
    let model = load();
    assert_eq!(model.config().arch, Architecture::Qwen3);
    for n in [1, 17] {
        assert_eq!(misses(&model, n, kv_head, ROUNDING), []);
    }
}

#[test]
fn the_wrong_rope_pairing_passes_at_position_0_and_fails_in_layer_0_later() {
    let mut model = load();
    assert_eq!(model.config.rope_pairing, RopePairing::Neox);
    model.config.rope_pairing = RopePairing::Normal;

    assert_eq!(misses(&model, 1, kv_head, ACCEPT), []);
    let wrong = misses(&model, 17, kv_head, ACCEPT);
    assert!(wrong.iter().all(|m| m.position > 0), "{wrong:?}");
    first_is(&wrong, "Qcur-0", 1);
}

/// Q and K are right, and only the mix of the values shows the mistake.
#[test]
fn the_wrong_kv_head_mapping_fails_in_layer_0() {
    for n in [1, 17] {
        let wrong = misses(&load(), n, |h, c| h % c.n_head_kv, ACCEPT);
        first_is(&wrong, "kqv_out-0", 0);
    }
}

#[test]
fn an_output_that_is_not_the_embedding_fails_at_the_logits() {
    let mut model = load();
    assert!(model.config.tied_output && model.output.is_none());
    let mut other = model.token_embd.clone();
    let Matrix::F32(values) = &mut other else {
        panic!("{other:?}");
    };
    values.rotate_left(model.config.n_embd);
    model.output = Some(other);
    let wrong = misses(&model, 17, kv_head, ACCEPT);
    first_is(&wrong, "logits", 0);
    assert!(wrong.iter().all(|m| m.tensor == "logits"), "{wrong:?}");
}

/// A head has 12 elements here, and `n_embd / n_head` is 8.
#[test]
fn a_head_width_from_the_model_width_does_not_load() {
    let mut m = tiny_qwen3();
    m.meta
        .retain(|(k, _)| !k.ends_with("key_length") && !k.ends_with("value_length"));
    match Model::load(&m.to_gguf()) {
        Err(Error::TensorShape {
            name,
            expected,
            actual,
        }) => assert_eq!(
            (name.as_str(), expected, actual),
            ("blk.0.attn_q.weight", vec![64, 64], vec![64, 96])
        ),
        other => panic!("{other:?}"),
    }
}

/// The mask: no result depends on a later token, to the bit. So one pass gives
/// the greedy choice after every prefix.
#[test]
fn a_prefix_has_the_same_bits_alone() {
    let (model, ids) = (load(), ids(17));
    let bits = |ids: &[u32]| -> Vec<u32> {
        let logits = model.forward(ids, |_| ()).unwrap();
        logits.iter().map(|v| v.to_bits()).collect()
    };
    let all = bits(&ids);
    for n in [1, 8, 16] {
        assert_eq!(bits(&ids[..n]), all[..n * model.n_vocab()], "{n}");
    }
}

#[test]
fn both_qk_norms_are_required() {
    for name in ["blk.2.attn_q_norm.weight", "blk.0.attn_k_norm.weight"] {
        let mut m = tiny_qwen3();
        m.weights.retain(|w| w.name != name);
        let got = Model::load(&m.to_gguf());
        assert!(
            matches!(&got, Err(Error::MissingTensor(n)) if n == name),
            "{got:?}"
        );
    }
}
