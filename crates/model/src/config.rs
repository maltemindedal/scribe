//! Hyperparameters read from GGUF metadata.

use gguf::{Gguf, Value};
use kernels::scalar::RopePairing;

use crate::{Error, Result};

/// Hyperparameters of a `llama` model. Every count is positive.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelConfig {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    /// Divides `n_head`.
    pub n_head_kv: usize,
    /// Elements per head. Even. `n_head * head_dim` need not equal `n_embd`.
    pub head_dim: usize,
    pub n_ctx: usize,
    pub rms_eps: f32,
    pub rope_freq_base: f32,
    /// Set by the architecture, not by the file.
    pub rope_pairing: RopePairing,
}

/// Every `llama.*` key [`ModelConfig::from_gguf`] or [`crate::Model::load`]
/// reads. Another one, such as `llama.rope.scaling.type`, changes what the
/// model computes.
const KEYS: [&str; 12] = [
    "llama.block_count",
    "llama.context_length",
    "llama.embedding_length",
    "llama.feed_forward_length",
    "llama.attention.head_count",
    "llama.attention.head_count_kv",
    "llama.attention.key_length",
    "llama.attention.value_length",
    "llama.attention.layer_norm_rms_epsilon",
    "llama.rope.dimension_count",
    "llama.rope.freq_base",
    VOCAB_SIZE,
];
pub(crate) const VOCAB_SIZE: &str = "llama.vocab_size";

fn bad(key: &str, reason: &'static str) -> Error {
    Error::BadValue {
        key: key.to_owned(),
        reason,
    }
}

/// A positive integer, or `None` when the key is absent.
pub(crate) fn count(gguf: &Gguf, key: &str) -> Result<Option<usize>> {
    gguf.get(key)
        .map(|v| {
            v.as_u64()
                .and_then(|v| usize::try_from(v).ok())
                .filter(|&v| v > 0)
                .ok_or_else(|| bad(key, "is not a positive integer"))
        })
        .transpose()
}

fn float(gguf: &Gguf, key: &str) -> Result<Option<f32>> {
    gguf.get(key)
        .map(|v: Value| {
            v.as_f32()
                .filter(|v| v.is_finite() && *v > 0.0)
                .ok_or_else(|| bad(key, "is not a positive finite f32"))
        })
        .transpose()
}

fn required<T>(key: &str, value: Option<T>) -> Result<T> {
    value.ok_or_else(|| Error::MissingKey(key.to_owned()))
}

impl ModelConfig {
    /// Reads the config, with llama.cpp's defaults for the optional keys.
    pub fn from_gguf(gguf: &Gguf) -> Result<Self> {
        const ARCH: &str = "general.architecture";
        let arch = required(ARCH, gguf.get(ARCH))?;
        match arch.as_str() {
            Some("llama") => {}
            Some(other) => return Err(Error::UnsupportedArchitecture(other.to_owned())),
            None => return Err(bad(ARCH, "is not a string")),
        }
        for (key, _) in gguf.kvs() {
            if key.starts_with("llama.") && !KEYS.contains(key) {
                return Err(Error::UnsupportedKey((*key).to_owned()));
            }
        }
        let need = |key: &str| required(key, count(gguf, key)?);

        let n_embd = need("llama.embedding_length")?;
        let n_head = need("llama.attention.head_count")?;
        const KV: &str = "llama.attention.head_count_kv";
        let n_head_kv = count(gguf, KV)?.unwrap_or(n_head);
        if !n_head.is_multiple_of(n_head_kv) {
            return Err(bad(KV, "does not divide the head count"));
        }

        const KEY_LEN: &str = "llama.attention.key_length";
        let head_dim = match count(gguf, KEY_LEN)? {
            Some(v) => v,
            None if n_embd.is_multiple_of(n_head) => n_embd / n_head,
            None => {
                return Err(bad(
                    "llama.attention.head_count",
                    "does not divide the embedding length, and there is no key length",
                ));
            }
        };
        if !head_dim.is_multiple_of(2) {
            return Err(bad(KEY_LEN, "is odd, so RoPE cannot pair the elements"));
        }
        if n_head.checked_mul(head_dim).is_none() {
            return Err(bad(KEY_LEN, "is too large"));
        }
        for key in ["llama.attention.value_length", "llama.rope.dimension_count"] {
            if count(gguf, key)?.is_some_and(|v| v != head_dim) {
                return Err(bad(key, "differs from the key length"));
            }
        }

        const EPS: &str = "llama.attention.layer_norm_rms_epsilon";
        Ok(ModelConfig {
            n_layer: need("llama.block_count")?,
            n_embd,
            n_ff: need("llama.feed_forward_length")?,
            n_head,
            n_head_kv,
            head_dim,
            n_ctx: need("llama.context_length")?,
            rms_eps: required(EPS, float(gguf, EPS)?)?,
            rope_freq_base: float(gguf, "llama.rope.freq_base")?.unwrap_or(10_000.0),
            rope_pairing: RopePairing::Normal,
        })
    }

    /// Width of the query projection.
    pub fn q_dim(&self) -> usize {
        self.n_head * self.head_dim
    }

    /// Width of the key and value projections.
    pub fn kv_dim(&self) -> usize {
        self.n_head_kv * self.head_dim
    }
}
