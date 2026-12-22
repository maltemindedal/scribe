//! Weights, resolved by name once while loading.

use std::collections::HashSet;

use gguf::{GgmlType, Gguf};

use crate::config::{ModelConfig, VOCAB_SIZE, count};
use crate::{Error, Result};

/// A loaded model. It owns decoded copies of the weights, so it does not
/// borrow the file.
#[derive(Debug)]
pub struct Model {
    pub(crate) config: ModelConfig,
    pub(crate) n_vocab: usize,
    /// One row of `n_embd` per token.
    pub(crate) token_embd: Vec<f32>,
    pub(crate) layers: Vec<Layer>,
    pub(crate) output_norm: Vec<f32>,
    pub(crate) output: Vec<f32>,
}

#[derive(Debug)]
pub(crate) struct Layer {
    pub attn_norm: Vec<f32>,
    pub attn_q: Vec<f32>,
    pub attn_k: Vec<f32>,
    pub attn_v: Vec<f32>,
    pub attn_output: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub ffn_gate: Vec<f32>,
    pub ffn_up: Vec<f32>,
    pub ffn_down: Vec<f32>,
}

struct Loader<'a> {
    data: &'a [u8],
    gguf: Gguf<'a>,
    used: HashSet<String>,
}

impl Loader<'_> {
    /// Decodes the F32 tensor `name`, which must have shape `dims`.
    fn take(&mut self, name: String, dims: &[usize]) -> Result<Vec<f32>> {
        let Some(info) = self.gguf.tensor(&name) else {
            return Err(Error::MissingTensor(name));
        };
        let expected: Vec<u64> = dims.iter().map(|&d| d as u64).collect();
        if info.dims() != expected {
            let actual = info.dims().to_vec();
            return Err(Error::TensorShape {
                name,
                expected,
                actual,
            });
        }
        if info.ggml_type != GgmlType::F32 {
            let actual = info.ggml_type;
            return Err(Error::TensorType { name, actual });
        }
        let bytes = self.gguf.tensor_bytes(self.data, &name)?;
        self.used.insert(name);
        let (values, _) = bytes.as_chunks::<4>();
        Ok(values.iter().map(|v| f32::from_le_bytes(*v)).collect())
    }
}

impl Model {
    /// Loads a model from the bytes of a GGUF file.
    pub fn load(data: &[u8]) -> Result<Model> {
        let gguf = Gguf::parse(data)?;
        let config = ModelConfig::from_gguf(&gguf)?;
        let (n_embd, n_ff) = (config.n_embd, config.n_ff);
        let (q, kv) = (config.q_dim(), config.kv_dim());

        const EMBD: &str = "token_embd.weight";
        let n_vocab = match (count(&gguf, VOCAB_SIZE)?, gguf.tensor(EMBD)) {
            (Some(n), _) => n,
            (None, None) => return Err(Error::MissingTensor(EMBD.to_owned())),
            (None, Some(t)) => t
                .dims()
                .get(1)
                .and_then(|&rows| usize::try_from(rows).ok())
                .ok_or_else(|| Error::MissingKey(VOCAB_SIZE.to_owned()))?,
        };

        let mut file = Loader {
            data,
            gguf,
            used: HashSet::new(),
        };
        let token_embd = file.take(EMBD.into(), &[n_embd, n_vocab])?;
        let mut layers = Vec::new();
        for i in 0..config.n_layer {
            let mut take =
                |part: &str, dims: &[usize]| file.take(format!("blk.{i}.{part}.weight"), dims);
            layers.push(Layer {
                attn_norm: take("attn_norm", &[n_embd])?,
                attn_q: take("attn_q", &[n_embd, q])?,
                attn_k: take("attn_k", &[n_embd, kv])?,
                attn_v: take("attn_v", &[n_embd, kv])?,
                attn_output: take("attn_output", &[q, n_embd])?,
                ffn_norm: take("ffn_norm", &[n_embd])?,
                ffn_gate: take("ffn_gate", &[n_embd, n_ff])?,
                ffn_up: take("ffn_up", &[n_embd, n_ff])?,
                ffn_down: take("ffn_down", &[n_ff, n_embd])?,
            });
        }
        let output_norm = file.take("output_norm.weight".into(), &[n_embd])?;
        // Tied output (no `output.weight`) belongs to #11 and #23.
        let output = file.take("output.weight".into(), &[n_embd, n_vocab])?;

        let unused = |t: &&gguf::TensorInfo| !file.used.contains(t.name);
        if let Some(t) = file.gguf.tensors().iter().find(unused) {
            return Err(Error::UnexpectedTensor(t.name.to_owned()));
        }
        Ok(Model {
            config,
            n_vocab,
            token_embd,
            layers,
            output_norm,
            output,
        })
    }

    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    pub fn n_vocab(&self) -> usize {
        self.n_vocab
    }
}
