//! Weights, resolved by name once while loading.

use gguf::{GgmlType, Gguf};
use kernels::Kernels;
use kernels::scalar::dequantize_row;

use crate::forward::zeros;
use crate::matrix::Matrix;
use crate::{Architecture, Error, ModelConfig, Result};

/// A loaded model. It owns copies of the weights, so it does not borrow the
/// file.
#[derive(Debug)]
pub struct Model {
    pub(crate) config: ModelConfig,
    /// One row of `n_embd` per token.
    pub(crate) token_embd: Matrix,
    pub(crate) layers: Vec<Layer>,
    pub(crate) output_norm: Vec<f32>,
    /// `None` for a tied model, which uses `token_embd`.
    pub(crate) output: Option<Matrix>,
    pub(crate) kernels: &'static Kernels,
}

#[derive(Debug)]
pub(crate) struct Layer {
    pub attn_norm: Vec<f32>,
    pub attn_q: Matrix,
    pub attn_k: Matrix,
    pub attn_v: Matrix,
    pub attn_output: Matrix,
    /// Qwen3 normalises the heads of Q and K.
    pub qk_norm: Option<QkNorm>,
    pub ffn_norm: Vec<f32>,
    pub ffn_gate: Matrix,
    pub ffn_up: Matrix,
    pub ffn_down: Matrix,
}

/// One weight for every head of Q and one for every head of K, each `head_dim` long.
#[derive(Debug)]
pub(crate) struct QkNorm {
    pub q: Vec<f32>,
    pub k: Vec<f32>,
}

/// The types a tensor can have. The norms are always F32.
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

impl Layer {
    fn matrices(&self) -> [&Matrix; 7] {
        [
            &self.attn_q,
            &self.attn_k,
            &self.attn_v,
            &self.attn_output,
            &self.ffn_gate,
            &self.ffn_up,
            &self.ffn_down,
        ]
    }
}

fn is_q8_0(matrix: &Matrix) -> bool {
    matches!(matrix, Matrix::Q8_0(_))
}

impl Model {
    /// Loads a model from the bytes of a GGUF file. The whole header is
    /// checked before the first weight is copied.
    ///
    /// Q8_0 matrices keep their blocks and take what they take in the file. F16
    /// and BF16 are decoded, so they take 4 bytes per weight.
    ///
    /// It has no limit on memory. To refuse a model before its weights are
    /// copied, call [`Budget::new`](crate::Budget::new) with
    /// [`weight_bytes`](crate::weight_bytes) first.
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
            let bytes = gguf.tensor_bytes(name)?;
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
        let matrix = |name: &str| -> Result<Matrix> {
            match gguf.tensor(name).map(|info| info.ggml_type) {
                Some(GgmlType::Q8_0) => Ok(Matrix::Q8_0(gguf.tensor_blocks(name)?.to_vec())),
                _ => Ok(Matrix::F32(take(name)?)),
            }
        };
        let mut layers = Vec::new();
        for i in 0..config.n_layer {
            let take = |part: &str| take(&format!("blk.{i}.{part}.weight"));
            let matrix = |part: &str| matrix(&format!("blk.{i}.{part}.weight"));
            layers.push(Layer {
                attn_norm: take("attn_norm")?,
                attn_q: matrix("attn_q")?,
                attn_k: matrix("attn_k")?,
                attn_v: matrix("attn_v")?,
                attn_output: matrix("attn_output")?,
                qk_norm: match config.has_qk_norm {
                    true => Some(QkNorm {
                        q: take("attn_q_norm")?,
                        k: take("attn_k_norm")?,
                    }),
                    false => None,
                },
                ffn_norm: take("ffn_norm")?,
                ffn_gate: matrix("ffn_gate")?,
                ffn_up: matrix("ffn_up")?,
                ffn_down: matrix("ffn_down")?,
            });
        }
        Ok(Model {
            token_embd: matrix("token_embd.weight")?,
            layers,
            output_norm: take("output_norm.weight")?,
            output: match config.tied_output {
                true => None,
                false => Some(matrix("output.weight")?),
            },
            kernels: Kernels::active(),
            config,
        })
    }

    /// Whether the pass applies a Q8_0 matrix. Looking up rows of a Q8_0
    /// embedding does not count, because it gives the same `f32` values.
    pub fn runs_q8_0(&self) -> bool {
        let output = self.output.as_ref().unwrap_or(&self.token_embd);
        let layer = |l: &Layer| l.matrices().into_iter().any(is_q8_0);
        is_q8_0(output) || self.layers.iter().any(layer)
    }

    /// The bytes of the weights as they are held here, which
    /// [`weight_bytes`](crate::weight_bytes) gives for the file.
    pub fn weight_bytes(&self) -> u64 {
        let floats = |v: &[f32]| size_of_val(v);
        let layer = |l: &Layer| {
            let matrices: usize = l.matrices().into_iter().map(Matrix::bytes).sum();
            let heads = l.qk_norm.as_ref();
            let heads = heads.map_or(0, |norm| floats(&norm.q) + floats(&norm.k));
            matrices + floats(&l.attn_norm) + floats(&l.ffn_norm) + heads
        };
        let layers: usize = self.layers.iter().map(layer).sum();
        let output = self.output.as_ref().map_or(0, Matrix::bytes);
        (self.token_embd.bytes() + layers + floats(&self.output_norm) + output) as u64
    }

    /// The kernels that the pass uses: [`Kernels::active`], unless
    /// [`set_kernels`](Self::set_kernels) has chosen others.
    pub fn kernels(&self) -> &'static Kernels {
        self.kernels
    }

    /// Runs the pass with `kernels`. The results keep their bits, so this is for
    /// comparing kernels in one process.
    pub fn set_kernels(&mut self, kernels: &'static Kernels) {
        self.kernels = kernels;
    }

    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    pub fn n_vocab(&self) -> usize {
        self.config.n_vocab
    }
}
