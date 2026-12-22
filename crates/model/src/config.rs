//! Hyperparameters read from GGUF metadata.
//!
//! Defaults and rules follow llama.cpp at the commit in `tools/llama.cpp/PIN`:
//! `load_hparams` and `llama_model_rope_type` in `src/llama-model.cpp`, and
//! `src/models/{llama,qwen2,qwen3}.cpp`. A wrong default gives fluent but
//! wrong text, not a crash.

use gguf::{Gguf, Value, ValueType};
use kernels::scalar::RopePairing;

use crate::{Error, Result};

/// A supported value of `general.architecture`. It is also the prefix of the
/// file's hyperparameter keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Architecture {
    Llama,
    Qwen2,
    Qwen3,
}

impl Architecture {
    pub fn name(self) -> &'static str {
        match self {
            Architecture::Llama => "llama",
            Architecture::Qwen2 => "qwen2",
            Architecture::Qwen3 => "qwen3",
        }
    }

    fn from_name(name: &str) -> Option<Self> {
        [Self::Llama, Self::Qwen2, Self::Qwen3]
            .into_iter()
            .find(|a| a.name() == name)
    }

    fn rope_pairing(self) -> RopePairing {
        match self {
            Architecture::Llama => RopePairing::Normal,
            Architecture::Qwen2 | Architecture::Qwen3 => RopePairing::Neox,
        }
    }

    /// Whether a file without `output.weight` is a tied model. GGUF has no key
    /// for tying, so each architecture has to decide. Where this is false,
    /// [`ModelConfig::check_tensors`] requires the tensor.
    fn absent_output_is_tied(self) -> bool {
        match self {
            Architecture::Llama | Architecture::Qwen2 | Architecture::Qwen3 => true,
        }
    }
}

/// Hyperparameters of a model. Every count is positive.
///
/// [`from_gguf`](Self::from_gguf) reads them. It does not compare them with
/// the tensors: [`check_tensors`](Self::check_tensors) does.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelConfig {
    pub arch: Architecture,
    pub n_layer: usize,
    pub n_vocab: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    /// Divides `n_head`.
    pub n_head_kv: usize,
    /// Elements per head, all of them rotated by RoPE. Even.
    /// `n_head * head_dim` need not equal `n_embd`.
    pub head_dim: usize,
    pub n_ctx: usize,
    pub rms_eps: f32,
    pub rope_freq_base: f32,
    /// Set by the architecture, not by the file.
    pub rope_pairing: RopePairing,
    /// Q and K are normalised per head before RoPE. Set by the architecture.
    pub has_qk_norm: bool,
    /// The Q, K and V projections have biases. Set by the architecture.
    pub has_qkv_bias: bool,
    /// The file has `rope_freqs.weight`, the frequency scaling of Llama 3.x.
    pub has_rope_freqs: bool,
    /// The output projection is the token embedding.
    pub tied_output: bool,
}

const VOCAB_SIZE: &str = "vocab_size";

/// Every key under the architecture's prefix that [`ModelConfig::from_gguf`]
/// reads. Another one, such as `rope.scaling.type`, changes what the model
/// computes.
const KEYS: [&str; 12] = [
    "block_count",
    "context_length",
    "embedding_length",
    "feed_forward_length",
    "attention.head_count",
    "attention.head_count_kv",
    "attention.key_length",
    "attention.value_length",
    "attention.layer_norm_rms_epsilon",
    "rope.dimension_count",
    "rope.freq_base",
    VOCAB_SIZE,
];

/// Keys that change what llama.cpp computes for any architecture: a transform
/// of some weights' inputs, and the precision of those inputs. No tensor gives
/// them away.
const SHARED_KEYS: [&str; 2] = ["prism.hadamard.", "general.tensor_extra."];

/// llama.cpp's `LLAMA_MAX_LAYERS`.
const MAX_LAYERS: usize = 512;

fn bad(key: &str, reason: &'static str) -> Error {
    Error::BadValue {
        key: key.to_owned(),
        reason,
    }
}

/// A positive integer, or `None` when the key is absent.
fn count(gguf: &Gguf, key: &str) -> Result<Option<usize>> {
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

/// The number of tokens. As in llama.cpp, `vocab_size` counts only for a file
/// without a tokenizer, and any other file needs its token list.
fn vocab_size(gguf: &Gguf, key: &str) -> Result<usize> {
    const TOKENS: &str = "tokenizer.ggml.tokens";
    let tokenizer = gguf.get("tokenizer.ggml.model").and_then(|v| v.as_str());
    if matches!(tokenizer, Some("no_vocab" | "none")) {
        return required(key, count(gguf, key)?);
    }
    required(TOKENS, gguf.get(TOKENS))?
        .as_array()
        .filter(|a| a.elem_type() == ValueType::String)
        .and_then(|a| usize::try_from(a.len()).ok())
        .filter(|&n| n > 0)
        .ok_or_else(|| bad(TOKENS, "is not a list of tokens"))
}

impl ModelConfig {
    /// Reads the config, with llama.cpp's defaults for the optional keys.
    pub fn from_gguf(gguf: &Gguf) -> Result<Self> {
        const ARCH: &str = "general.architecture";
        let arch = required(ARCH, gguf.get(ARCH))?;
        let arch = arch.as_str().ok_or_else(|| bad(ARCH, "is not a string"))?;
        let arch = Architecture::from_name(arch)
            .ok_or_else(|| Error::UnsupportedArchitecture(arch.to_owned()))?;
        for (key, _) in gguf.kvs() {
            let suffix = key
                .strip_prefix(arch.name())
                .and_then(|k| k.strip_prefix('.'));
            if suffix.is_some_and(|s| !KEYS.contains(&s))
                || SHARED_KEYS.iter().any(|k| key.starts_with(k))
            {
                return Err(Error::UnsupportedKey((*key).to_owned()));
            }
        }
        // One shard has only some of the tensors. If `output.weight` is in
        // another one, this shard would look like a tied model.
        const SPLIT: &str = "split.count";
        if gguf
            .get(SPLIT)
            .is_some_and(|v| !matches!(v.as_u64(), Some(0 | 1)))
        {
            return Err(bad(
                SPLIT,
                "is not 0 or 1, and split files are not supported",
            ));
        }
        let key = |suffix: &str| format!("{}.{suffix}", arch.name());
        let need = |suffix: &str| {
            let key = key(suffix);
            required(&key, count(gguf, &key)?)
        };

        let n_embd = need("embedding_length")?;
        let heads = key("attention.head_count");
        let n_head = required(&heads, count(gguf, &heads)?)?;
        let kv_heads = key("attention.head_count_kv");
        let n_head_kv = count(gguf, &kv_heads)?.unwrap_or(n_head);
        if !n_head.is_multiple_of(n_head_kv) {
            return Err(bad(&kv_heads, "does not divide the head count"));
        }

        // Each length has this default. Neither defaults to the other.
        let length_or_default = |key: &str| match count(gguf, key)? {
            Some(v) => Ok(v),
            None if n_embd.is_multiple_of(n_head) => Ok(n_embd / n_head),
            None => Err(bad(
                &heads,
                "does not divide the embedding length, and a key or value length is absent",
            )),
        };
        let key_length = key("attention.key_length");
        let head_dim = length_or_default(&key_length)?;
        if !head_dim.is_multiple_of(2) {
            return Err(bad(
                &key_length,
                "(by default the embedding length over the head count) is odd, so RoPE cannot pair the elements",
            ));
        }
        let Some(q_dim) = n_head.checked_mul(head_dim) else {
            return Err(bad(&key_length, "is too large"));
        };
        if arch == Architecture::Qwen2 && q_dim != n_embd {
            return Err(bad(
                &key_length,
                "times the head count is not the embedding length, as qwen2 needs",
            ));
        }
        let value_length = key("attention.value_length");
        if length_or_default(&value_length)? != head_dim {
            return Err(bad(
                &value_length,
                "(by default the embedding length over the head count) differs from the key length",
            ));
        }
        let rope_dims = key("rope.dimension_count");
        if count(gguf, &rope_dims)?.is_some_and(|v| v != head_dim) {
            return Err(bad(&rope_dims, "differs from the key length"));
        }

        let layers = key("block_count");
        let n_layer = required(&layers, count(gguf, &layers)?)?;
        if n_layer > MAX_LAYERS {
            return Err(bad(&layers, "is more than 512"));
        }

        let eps = key("attention.layer_norm_rms_epsilon");
        let has_output = gguf.tensor("output.weight").is_some();
        Ok(ModelConfig {
            arch,
            n_layer,
            n_vocab: vocab_size(gguf, &key(VOCAB_SIZE))?,
            n_embd,
            n_ff: need("feed_forward_length")?,
            n_head,
            n_head_kv,
            head_dim,
            n_ctx: need("context_length")?,
            rms_eps: required(&eps, float(gguf, &eps)?)?,
            rope_freq_base: float(gguf, &key("rope.freq_base"))?.unwrap_or(10_000.0),
            rope_pairing: arch.rope_pairing(),
            has_qk_norm: arch == Architecture::Qwen3,
            has_qkv_bias: arch == Architecture::Qwen2,
            has_rope_freqs: gguf.tensor("rope_freqs.weight").is_some(),
            tied_output: !has_output && arch.absent_output_is_tied(),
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
