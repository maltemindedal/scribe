//! The forward pass against llama.cpp, the two mistakes that do not crash,
//! and one test per loading rule. Each rule test changes one thing in a
//! model that loads.

use std::collections::HashMap;

use bench::dump::Tensor;
use gguf::{GgmlType, Gguf};
use kernels::scalar::{RopePairing, dequantize_row, f16_to_f32, f32_to_f16};

use crate::forward::{KvHead, kv_head};
use crate::{Activation, Architecture, Error, Model, ModelConfig};

#[path = "../../../tools/tiny-model/reference.rs"]
mod reference;
#[path = "../../../tools/tiny-model/tiny_model.rs"]
pub(crate) mod tiny_model;

use reference::{ACCEPT, Miss, ROUNDING, ids_text, misses};
use tiny_model::{Meta, TinyModel};

fn load(tiny: &TinyModel) -> Result<Model, Error> {
    Model::load(&tiny.to_gguf())
}

pub(crate) fn ids(n: usize) -> Vec<u32> {
    let ids: Vec<u32> = ids_text(n)
        .split_whitespace()
        .map(|id| id.parse().unwrap())
        .collect();
    assert_eq!(ids.len(), n);
    ids
}

fn run(model: &Model, n: usize, kv_head: KvHead, bound: f64) -> Vec<Miss> {
    let mut seen = HashMap::new();
    let logits = model
        .forward_with(&ids(n), kv_head, |a: Activation| {
            let name = match a.layer {
                Some(layer) => format!("{}-{layer}", a.name),
                None => a.name.to_owned(),
            };
            let data = a.data.to_vec();
            seen.insert(name, Tensor { ne: a.ne, data });
        })
        .unwrap();
    let ne = [model.n_vocab(), n, 1, 1];
    seen.insert("logits".into(), Tensor { ne, data: logits });
    misses(n, bound, |name| seen.get(name).cloned())
}

#[test]
fn every_layer_and_the_logits_match_llama_cpp() {
    let model = load(&TinyModel::new()).unwrap();
    for n in [1, 17] {
        assert_eq!(run(&model, n, kv_head, ROUNDING), []);
    }
}

#[test]
fn the_wrong_rope_pairing_passes_at_position_0_and_fails_later() {
    let mut model = load(&TinyModel::new()).unwrap();
    assert_eq!(model.config.rope_pairing, RopePairing::Normal);
    model.config.rope_pairing = RopePairing::Neox;

    assert_eq!(run(&model, 1, kv_head, ROUNDING), []);
    let wrong = run(&model, 17, kv_head, ACCEPT);
    println!("NEOX pairing first fails at {:?}", wrong.first());
    assert!(wrong.iter().all(|m| m.position > 0), "{wrong:?}");
    let first = wrong.first().expect("the wrong pairing passed");
    assert_eq!((first.tensor.as_str(), first.position), ("l_out-0", 1));
}

#[test]
fn the_wrong_kv_head_mapping_fails() {
    let model = load(&TinyModel::new()).unwrap();
    for n in [1, 17] {
        let wrong = run(&model, n, |h, c| h % c.n_head_kv, ACCEPT);
        println!("h % n_kv first fails at {:?}", wrong.first());
        let first = wrong.first().expect("the wrong mapping passed");
        assert_eq!((first.tensor.as_str(), first.position), ("l_out-0", 0));
    }
}

/// A tied model runs like an untied one whose output is a copy of the
/// embedding. The untied pass is checked against llama.cpp above.
#[test]
fn a_tied_model_reuses_the_embedding() {
    let tiny = TinyModel::new();
    let mut tied = tiny.clone();
    let output = tied.weights.pop().unwrap();
    assert_eq!(output.name, "output.weight");
    let mut copied = tiny.clone();
    assert_eq!(copied.weights[0].name, "token_embd.weight");
    copied.weights.last_mut().unwrap().data = copied.weights[0].data.clone();

    let logits = |m: &TinyModel| {
        let logits = load(m).unwrap().forward(&ids(17), |_| ()).unwrap();
        logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    };
    assert_eq!(logits(&tied), logits(&copied));
    assert_ne!(logits(&tied), logits(&tiny));

    let model = load(&tied).unwrap();
    assert!(model.config.tied_output);
    assert!(model.output.is_none(), "the embedding is held twice");
}

#[test]
fn every_tensor_is_required() {
    let tiny = TinyModel::new();
    for i in 0..tiny.weights.len() {
        let mut m = tiny.clone();
        let removed = m.weights.remove(i).name;
        if removed == "output.weight" {
            continue; // Without it the model is tied.
        }
        match load(&m) {
            Err(Error::MissingTensor(name)) => assert_eq!(name, removed),
            other => panic!("{removed}: {other:?}"),
        }
    }
}

#[test]
fn every_tensor_shape_is_checked() {
    let tiny = TinyModel::new();
    for i in 0..tiny.weights.len() {
        // The same bytes with the dimensions reversed, or one element more.
        let mut m = tiny.clone();
        let w = &mut m.weights[i];
        let (changed, before) = (w.name.clone(), w.dims.clone());
        if w.dims.len() == 2 {
            w.dims.reverse();
        } else {
            w.dims[0] += 1;
            w.data.push(1.0);
        }
        let after = w.dims.clone();
        match load(&m) {
            Err(Error::TensorShape {
                name,
                expected,
                actual,
            }) => assert_eq!((name, expected, actual), (changed, before, after)),
            other => panic!("{changed}: {other:?}"),
        }
    }
}

#[test]
fn a_norm_that_is_not_f32_is_named() {
    const NAME: &[u8] = b"output_norm.weight";
    let mut bytes = TinyModel::new().to_gguf();
    let at = bytes.windows(NAME.len()).position(|w| w == NAME).unwrap();
    // The type follows the name, a u32 dimension count and one u64 dimension.
    // I32 (26) has the size of F32, so the file stays valid.
    let ty = at + NAME.len() + 4 + 8;
    assert_eq!(bytes[ty..ty + 4], 0u32.to_le_bytes());
    bytes[ty..ty + 4].copy_from_slice(&26u32.to_le_bytes());
    let got = Model::load(&bytes);
    assert!(
        matches!(&got, Err(Error::TensorType { name, .. }) if name.as_bytes() == NAME),
        "{got:?}"
    );
}

/// The file of `tiny` with every matrix encoded as `ty`.
fn with_matrices(tiny: &TinyModel, ty: GgmlType, encode: impl Fn(&[f32]) -> Vec<u8>) -> Vec<u8> {
    with_some_matrices(tiny, |_| true, ty, encode)
}

/// The file of `tiny` with the matrices that `pick` names encoded as `ty`. The
/// type and the offset of a tensor follow its name and dimensions, so the
/// header keeps its size.
pub(crate) fn with_some_matrices(
    tiny: &TinyModel,
    pick: impl Fn(&str) -> bool,
    ty: GgmlType,
    encode: impl Fn(&[f32]) -> Vec<u8>,
) -> Vec<u8> {
    let mut out = tiny.to_gguf();
    out.truncate(Gguf::parse(&out).unwrap().tensor_data_offset() as usize);
    let start = out.len();
    for w in &tiny.weights {
        let (ty, bytes) = match w.dims.len() == 2 && pick(&w.name) {
            true => (ty, encode(&w.data)),
            false => (
                GgmlType::F32,
                w.data.iter().flat_map(|v| v.to_le_bytes()).collect(),
            ),
        };
        let mut key = (w.name.len() as u64).to_le_bytes().to_vec();
        key.extend(w.name.as_bytes());
        let name = out[..start].windows(key.len()).position(|k| k == key);
        let at = name.unwrap() + key.len() + 4 + 8 * w.dims.len();
        let offset = (out.len() - start) as u64;
        out[at..][..4].copy_from_slice(&ty.id().to_le_bytes());
        out[at + 4..][..8].copy_from_slice(&offset.to_le_bytes());
        out.extend(bytes);
        out.resize(out.len().next_multiple_of(32), 0);
    }
    out
}

/// A Q8_0 block for each 32 values: the scale as `f16`, then 32 `i8`.
pub(crate) fn q8_0(values: &[f32]) -> Vec<u8> {
    let blocks = values.as_chunks::<32>().0.iter();
    blocks
        .flat_map(|block| {
            let largest = block
                .iter()
                .fold(0.0, |m, v| if v.abs() > m { v.abs() } else { m });
            let scale = f32_to_f16(largest / 127.0);
            let q = block.map(|v| (v / f16_to_f32(scale)).round() as i8);
            let q = q.into_iter().flat_map(i8::to_le_bytes);
            scale.to_le_bytes().into_iter().chain(q)
        })
        .collect()
}

type Encode<'a> = &'a dyn Fn(&[f32]) -> Vec<u8>;

/// The pass on converted weights has the bits of the pass on an F32 file with
/// the values they stand for.
#[test]
fn f16_and_bf16_matrices_run_as_the_values_they_hold() {
    let tiny = TinyModel::new();
    let f16 = |v: &[f32]| {
        v.iter()
            .flat_map(|v| f32_to_f16(*v).to_le_bytes())
            .collect()
    };
    let bf16 = |v: &[f32]| {
        let upper = v.iter().map(|v| (v.to_bits() >> 16) as u16);
        upper.flat_map(u16::to_le_bytes).collect()
    };
    let encoders: [(GgmlType, Encode); 2] = [(GgmlType::F16, &f16), (GgmlType::Bf16, &bf16)];
    let logits = |file: &[u8]| {
        let logits = Model::load(file)
            .unwrap()
            .forward(&ids(17), |_| ())
            .unwrap();
        logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    };
    for (ty, encode) in encoders {
        let mut decoded = tiny.clone();
        for w in decoded.weights.iter_mut().filter(|w| w.dims.len() == 2) {
            let bytes = encode(&w.data);
            dequantize_row(ty.id(), &bytes, &mut w.data).unwrap();
        }
        assert_ne!(decoded, tiny, "{ty} holds every value exactly");
        let file = with_matrices(&tiny, ty, encode);
        assert_eq!(logits(&file), logits(&decoded.to_gguf()), "{ty}");
    }
}

/// These have a dequantiser or a size, and the pass still does not run them.
#[test]
#[expect(clippy::disallowed_methods, reason = "the test sets the size")]
fn a_type_the_pass_does_not_run_is_named() {
    let tiny = TinyModel::new();
    for (ty, bytes) in [(GgmlType::Q4_0, 18), (GgmlType::Q4_1, 20)] {
        let file = with_matrices(&tiny, ty, |v| vec![0; v.len() / 32 * bytes]);
        let e = Model::load(&file).unwrap_err();
        assert!(
            matches!(&e, Error::CannotRunTypes(t) if *t == [ty]),
            "{e:?}"
        );
        let want = format!(
            "running tensors of type {ty} is not supported yet, only f32, f16, bf16 and q8_0"
        );
        assert_eq!(e.to_string(), want);
    }
}

#[test]
fn a_tensor_the_pass_would_ignore_is_an_error() {
    for name in ["blk.0.attn_q.bias", "blk.3.attn_norm.weight"] {
        let mut m = TinyModel::new();
        let mut extra = m.weights[1].clone();
        extra.name = name.into();
        m.weights.push(extra);
        let got = load(&m);
        assert!(
            matches!(&got, Err(Error::UnexpectedTensor(n)) if n == name),
            "{got:?}"
        );
    }
}

#[test]
fn token_ids_are_checked() {
    let model = load(&TinyModel::new()).unwrap();
    let run = |ids: &[u32]| {
        let logits = model.forward(ids, |_| ());
        // The check on its own gives the same answer, before anything is computed.
        let checked = model.check_ids(ids).map_err(|e| e.to_string());
        assert_eq!(checked.err(), logits.as_ref().err().map(|e| e.to_string()));
        logits
    };
    assert_eq!(run(&[0, 99]).unwrap().len(), 200);
    for id in [100, u32::MAX] {
        let got = run(&[0, id]);
        assert!(
            matches!(got, Err(Error::TokenOutOfRange { position: 1, id: i, n_vocab: 100 }) if i == id),
            "{got:?}"
        );
    }
    assert!(matches!(run(&[]), Err(Error::NoTokens)));
    assert_eq!(run(&[1; 128]).unwrap().len(), 12_800);
    assert!(matches!(
        run(&[1; 129]),
        Err(Error::TooManyTokens {
            count: 129,
            n_ctx: 128
        })
    ));
}

/// The config of the tiny model after `change`.
fn config(change: impl FnOnce(&mut Vec<(&'static str, Meta)>)) -> Result<ModelConfig, Error> {
    let mut m = TinyModel::new();
    change(&mut m.meta);
    ModelConfig::from_gguf(&Gguf::parse(&m.to_gguf()).unwrap())
}

fn set(key: &'static str, value: Meta) -> Result<ModelConfig, Error> {
    config(|meta| {
        meta.retain(|(k, _)| *k != key);
        meta.push((key, value));
    })
}

fn without(key: &str) -> Result<ModelConfig, Error> {
    config(|meta| {
        let before = meta.len();
        meta.retain(|(k, _)| *k != key);
        assert_eq!(meta.len(), before - 1, "{key}");
    })
}

#[test]
fn the_config_is_what_the_file_says() {
    let want = ModelConfig {
        arch: Architecture::Llama,
        n_layer: 3,
        n_vocab: 100,
        n_embd: 64,
        n_ff: 160,
        n_head: 8,
        n_head_kv: 4,
        head_dim: 12,
        n_ctx: 128,
        rms_eps: 1.0 / 1024.0,
        rope_freq_base: 500.0,
        rope_pairing: RopePairing::Normal,
        has_qk_norm: false,
        has_qkv_bias: false,
        has_rope_freqs: false,
        tied_output: false,
    };
    let got = config(|_| ()).unwrap();
    assert_eq!((got.q_dim(), got.kv_dim()), (96, 48));
    assert_eq!(got, want);
}

#[test]
fn absent_keys_have_llama_cpp_defaults_or_are_errors() {
    assert_eq!(
        without("llama.attention.head_count_kv").unwrap().n_head_kv,
        8
    );
    let c = without("llama.rope.freq_base").unwrap();
    assert_eq!(c.rope_freq_base, 10_000.0);
    let c = config(|m| m.retain(|(k, _)| !k.ends_with("_length") || !k.contains("attention")));
    assert_eq!(c.unwrap().head_dim, 8);

    for key in [
        "general.architecture",
        "llama.block_count",
        "llama.context_length",
        "llama.embedding_length",
        "llama.feed_forward_length",
        "llama.attention.head_count",
        "llama.attention.layer_norm_rms_epsilon",
        "llama.vocab_size",
    ] {
        let got = without(key);
        assert!(
            matches!(&got, Err(Error::MissingKey(k)) if k == key),
            "{got:?}"
        );
    }
}

#[test]
fn values_the_pass_cannot_honour_are_errors() {
    for (key, value) in [
        ("general.architecture", Meta::U32(1)),
        ("llama.block_count", Meta::U32(0)),
        ("llama.block_count", Meta::F32(3.0)),
        ("llama.attention.head_count_kv", Meta::U32(3)),
        ("llama.attention.key_length", Meta::U32(11)),
        ("llama.attention.value_length", Meta::U32(8)),
        ("llama.rope.dimension_count", Meta::U32(8)),
        ("llama.rope.freq_base", Meta::F32(0.0)),
        (
            "llama.attention.layer_norm_rms_epsilon",
            Meta::F32(f32::NAN),
        ),
    ] {
        let got = set(key, value);
        assert!(
            matches!(&got, Err(Error::BadValue { key: k, .. }) if k == key),
            "{key}: {got:?}"
        );
    }
    let got = set("general.architecture", Meta::Str("gemma3"));
    assert!(
        matches!(&got, Err(Error::UnsupportedArchitecture(a)) if a == "gemma3"),
        "{got:?}"
    );
    let got = set("llama.rope.scaling.type", Meta::Str("linear"));
    assert!(
        matches!(&got, Err(Error::UnsupportedKey(k)) if k == "llama.rope.scaling.type"),
        "{got:?}"
    );
}
