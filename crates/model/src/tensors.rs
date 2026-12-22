//! Compares the tensors a file lists with the config.

use std::collections::HashMap;

use gguf::{GgmlType, Gguf, TensorInfo};

use crate::{Architecture, Error, ModelConfig, Result};

/// The tensors of a file that no check has asked for yet.
struct Unchecked<'g, 'a> {
    tensors: HashMap<&'a str, &'g TensorInfo<'a>>,
    /// Types in the file that `gguf` does not hand out.
    unsupported: Vec<GgmlType>,
}

impl Unchecked<'_, '_> {
    /// Requires the tensor `name` with shape `dims`. One-dimensional tensors
    /// are norms, biases and RoPE factors, which are always F32.
    fn check(&mut self, name: String, dims: &[usize]) -> Result<()> {
        let Some(info) = self.tensors.remove(name.as_str()) else {
            return Err(Error::MissingTensor(name));
        };
        let expected: Vec<u64> = dims.iter().map(|&d| d as u64).collect();
        if info.dims() != expected {
            return Err(Error::TensorShape {
                name,
                expected,
                actual: info.dims().to_vec(),
            });
        }
        let actual = info.ggml_type;
        let float = matches!(actual, GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16);
        let quantised = actual.block_size() > 1 && !self.unsupported.contains(&actual);
        let (fits, expected) = match dims {
            [_] => (actual == GgmlType::F32, "F32"),
            _ => (float || quantised, "a float or supported quantised type"),
        };
        if !fits {
            return Err(Error::TensorType {
                name,
                actual,
                expected,
            });
        }
        Ok(())
    }
}

impl ModelConfig {
    /// Checks that `gguf` lists exactly the tensors this config describes,
    /// each with the right shape and a possible type.
    ///
    /// It reads only the header, so it runs before any weight is copied. A
    /// tensor the config does not describe is an error, as in llama.cpp.
    pub fn check_tensors(&self, gguf: &Gguf) -> Result<()> {
        let (n_embd, n_ff, n_vocab) = (self.n_embd, self.n_ff, self.n_vocab);
        let (q, kv) = (self.q_dim(), self.kv_dim());
        let mut file = Unchecked {
            tensors: gguf.tensors().iter().map(|t| (t.name, t)).collect(),
            unsupported: gguf.unsupported_types(),
        };

        file.check("token_embd.weight".into(), &[n_embd, n_vocab])?;
        for i in 0..self.n_layer {
            let mut check =
                |part: &str, dims: &[usize]| file.check(format!("blk.{i}.{part}"), dims);
            check("attn_norm.weight", &[n_embd])?;
            check("attn_q.weight", &[n_embd, q])?;
            check("attn_k.weight", &[n_embd, kv])?;
            check("attn_v.weight", &[n_embd, kv])?;
            check("attn_output.weight", &[q, n_embd])?;
            check("ffn_norm.weight", &[n_embd])?;
            check("ffn_gate.weight", &[n_embd, n_ff])?;
            check("ffn_up.weight", &[n_embd, n_ff])?;
            check("ffn_down.weight", &[n_ff, n_embd])?;
            if self.has_qk_norm {
                check("attn_q_norm.weight", &[self.head_dim])?;
                check("attn_k_norm.weight", &[self.head_dim])?;
            }
            if self.has_qkv_bias {
                check("attn_q.bias", &[q])?;
                check("attn_k.bias", &[kv])?;
                check("attn_v.bias", &[kv])?;
            }
        }
        file.check("output_norm.weight".into(), &[n_embd])?;
        if !self.tied_output {
            file.check("output.weight".into(), &[n_embd, n_vocab])?;
        }
        // llama.cpp reads the factors for `llama` and for neither Qwen.
        if self.has_rope_freqs && self.arch == Architecture::Llama {
            file.check("rope_freqs.weight".into(), &[self.head_dim / 2])?;
        }

        let extra = |t: &&TensorInfo| file.tensors.contains_key(t.name);
        match gguf.tensors().iter().find(extra) {
            Some(t) => Err(Error::UnexpectedTensor(t.name.to_owned())),
            None => Ok(()),
        }
    }
}
