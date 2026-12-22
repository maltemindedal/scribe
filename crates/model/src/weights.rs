//! Weights, resolved by name once while loading.

use gguf::{GgmlType, Gguf};

use crate::{Architecture, Error, ModelConfig, Result};

/// A loaded model. It owns decoded copies of the weights, so it does not
/// borrow the file.
#[derive(Debug)]
pub struct Model {
    pub(crate) config: ModelConfig,
    /// One row of `n_embd` per token.
    pub(crate) token_embd: Vec<f32>,
    pub(crate) layers: Vec<Layer>,
    pub(crate) output_norm: Vec<f32>,
    /// `None` for a tied model, which uses `token_embd`.
    pub(crate) output: Option<Vec<f32>>,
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

/// Rejects a valid model that the forward pass would compute wrongly.
fn check_runnable(config: &ModelConfig, gguf: &Gguf) -> Result<()> {
    if config.arch != Architecture::Llama {
        return Err(Error::CannotRun(config.arch));
    }
    if config.has_rope_freqs {
        return Err(Error::UnexpectedTensor("rope_freqs.weight".to_owned()));
    }
    let quantised = |t: &&gguf::TensorInfo| t.ggml_type != GgmlType::F32;
    if let Some(t) = gguf.tensors().iter().find(quantised) {
        return Err(Error::TensorType {
            name: t.name.to_owned(),
            actual: t.ggml_type,
            expected: "F32 to run",
        });
    }
    Ok(())
}

impl Model {
    /// Loads a model from the bytes of a GGUF file. The whole header is
    /// checked before the first weight is copied.
    pub fn load(data: &[u8]) -> Result<Model> {
        let gguf = Gguf::parse(data)?;
        let config = ModelConfig::from_gguf(&gguf)?;
        config.check_tensors(&gguf)?;
        check_runnable(&config, &gguf)?;

        let take = |name: &str| -> Result<Vec<f32>> {
            let (values, _) = gguf.tensor_bytes(data, name)?.as_chunks::<4>();
            Ok(values.iter().map(|v| f32::from_le_bytes(*v)).collect())
        };
        let mut layers = Vec::new();
        for i in 0..config.n_layer {
            let take = |part: &str| take(&format!("blk.{i}.{part}.weight"));
            layers.push(Layer {
                attn_norm: take("attn_norm")?,
                attn_q: take("attn_q")?,
                attn_k: take("attn_k")?,
                attn_v: take("attn_v")?,
                attn_output: take("attn_output")?,
                ffn_norm: take("ffn_norm")?,
                ffn_gate: take("ffn_gate")?,
                ffn_up: take("ffn_up")?,
                ffn_down: take("ffn_down")?,
            });
        }
        Ok(Model {
            token_embd: take("token_embd.weight")?,
            layers,
            output_norm: take("output_norm.weight")?,
            output: match config.tied_output {
                true => None,
                false => Some(take("output.weight")?),
            },
            config,
        })
    }

    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    pub fn n_vocab(&self) -> usize {
        self.config.n_vocab
    }
}
