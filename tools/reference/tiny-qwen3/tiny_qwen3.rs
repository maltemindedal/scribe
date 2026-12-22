//! The generated `llama` model of `tools/tiny-model` as a tied `qwen3` one, to
//! check the forward pass against Hugging Face `transformers` (#23).
//!
//! It keeps the shapes, so 8 query heads of 12 share 4 KV heads and the
//! attention width (96) is not the model width (64). Every weight is taken from
//! that model. The bytes depend on nothing but the two files.

use super::tiny_model::{HEAD_DIM, Meta, N_LAYER, TinyModel, Weight};

/// The keys under the architecture's prefix, for `llama` and `qwen3`.
const KEYS: [(&str, &str); 11] = [
    ("llama.block_count", "qwen3.block_count"),
    ("llama.context_length", "qwen3.context_length"),
    ("llama.embedding_length", "qwen3.embedding_length"),
    ("llama.feed_forward_length", "qwen3.feed_forward_length"),
    ("llama.attention.head_count", "qwen3.attention.head_count"),
    (
        "llama.attention.head_count_kv",
        "qwen3.attention.head_count_kv",
    ),
    ("llama.attention.key_length", "qwen3.attention.key_length"),
    (
        "llama.attention.value_length",
        "qwen3.attention.value_length",
    ),
    (
        "llama.attention.layer_norm_rms_epsilon",
        "qwen3.attention.layer_norm_rms_epsilon",
    ),
    ("llama.rope.freq_base", "qwen3.rope.freq_base"),
    ("llama.vocab_size", "qwen3.vocab_size"),
];

pub fn tiny_qwen3() -> TinyModel {
    let mut m = TinyModel::new();
    for (key, value) in &mut m.meta {
        match (*key, &value) {
            ("general.architecture", _) => *value = Meta::Str("qwen3"),
            ("general.name", _) => *value = Meta::Str("scribe-tiny-qwen3-f32"),
            _ => {
                if let Some((_, qwen3)) = KEYS.iter().find(|(llama, _)| llama == key) {
                    *key = qwen3;
                }
            }
        }
    }
    // The model is tied.
    m.weights.retain(|w| w.name != "output.weight");
    // The norm weights are in [0.5, 1.5) and all different, so the place of the
    // QK-norm matters: a rotation does not change what the norm divides by.
    let head = HEAD_DIM as usize;
    for i in 0..N_LAYER {
        let from = format!("blk.{i}.attn_norm.weight");
        let source = m.weights.iter().find(|w| w.name == from);
        let source = source.map(|w| w.data.clone()).unwrap_or_default();
        for (part, values) in ["attn_q_norm", "attn_k_norm"]
            .iter()
            .zip(source.chunks(head))
        {
            m.weights.push(Weight {
                name: format!("blk.{i}.{part}.weight"),
                dims: vec![HEAD_DIM],
                data: values.to_vec(),
            });
        }
    }
    m
}
