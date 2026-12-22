//! Weights, resolved by name once while loading.

use gguf::{GgmlType, Gguf};
use kernels::scalar::dequantize_row;

use crate::forward::zeros;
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
    /// Qwen3 normalises the heads of Q and K.
    pub qk_norm: Option<QkNorm>,
    pub ffn_norm: Vec<f32>,
    pub ffn_gate: Vec<f32>,
    pub ffn_up: Vec<f32>,
    pub ffn_down: Vec<f32>,
}

/// One weight for every head of Q and one for every head of K, each `head_dim` long.
#[derive(Debug)]
pub(crate) struct QkNorm {
    pub q: Vec<f32>,
    pub k: Vec<f32>,
}

/// The types that become `f32` while loading.
const TYPES: [GgmlType; 4] = [GgmlType::F32, GgmlType::F16, GgmlType::Bf16, GgmlType::Q8_0];

/// Rejects a valid model that the forward pass would compute wrongly.
fn check_runnable(config: &ModelConfig, gguf: &Gguf) -> Result<()> {
    if config.arch == Architecture::Qwen2 {
        return Err(Error::CannotRun(config.arch));
    }
    if config.has_rope_freqs {
        return Err(Error::UnexpectedTensor("rope_freqs.weight".to_owned()));
    }
    let mut types = Vec::new();
    for t in gguf.tensors() {
        if !TYPES.contains(&t.ggml_type) && !types.contains(&t.ggml_type) {
            types.push(t.ggml_type);
        }
    }
    if !types.is_empty() {
        return Err(Error::CannotRunTypes(types));
    }
    Ok(())
}

impl Model {
    /// Loads a model from the bytes of a GGUF file. The whole header is
    /// checked before the first weight is copied.
    ///
    /// F16, BF16 and Q8_0 weights are decoded, so a model takes 4 bytes per
    /// weight whatever its file has.
    pub fn load(data: &[u8]) -> Result<Model> {
        let gguf = Gguf::parse(data)?;
        let config = ModelConfig::from_gguf(&gguf)?;
        config.check_tensors(&gguf)?;
        check_runnable(&config, &gguf)?;

        let take = |name: &str| -> Result<Vec<f32>> {
            let info = gguf
                .tensor(name)
                .ok_or_else(|| Error::MissingTensor(name.to_owned()))?;
            // The file has these bytes, and a type above has at most 32 values
            // in 34 bytes, so the file bounds the allocation.
            let bytes = gguf.tensor_bytes(data, name)?;
            let blocks = bytes.len() / info.ggml_type.type_size() as usize;
            let mut values = zeros(blocks * info.ggml_type.block_size() as usize);
            dequantize_row(info.ggml_type.id(), bytes, &mut values).map_err(|error| {
                Error::Dequantize {
                    name: name.to_owned(),
                    error,
                }
            })?;
            Ok(values)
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
                qk_norm: match config.has_qk_norm {
                    true => Some(QkNorm {
                        q: take("attn_q_norm")?,
                        k: take("attn_k_norm")?,
                    }),
                    false => None,
                },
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
