//! A small `llama` GGUF with generated F32 weights, for checking the forward
//! pass against llama.cpp (#98). The bytes depend on nothing but this file.
//!
//! Every width differs from the others, so a swapped dimension changes a
//! shape: the attention width (8 heads of 12) is not the model width (64).
//! The weights are pseudo-random. The model cannot produce readable text.

pub const SEED: u64 = 98;
pub const N_LAYER: u64 = 3;
pub const N_EMBD: u64 = 64;
pub const N_HEAD: u64 = 8;
pub const N_HEAD_KV: u64 = 4;
pub const HEAD_DIM: u64 = 12;
pub const N_FF: u64 = 160;
pub const N_VOCAB: u64 = 100;
pub const N_CTX: u64 = 128;

const ALIGNMENT: usize = 32;

#[derive(Clone, Debug, PartialEq)]
pub enum Meta {
    U32(u32),
    F32(f32),
    Str(&'static str),
}

/// An F32 tensor. `dims` are in ggml order: `dims[0]` is contiguous.
#[derive(Clone, Debug, PartialEq)]
pub struct Weight {
    pub name: String,
    pub dims: Vec<u64>,
    pub data: Vec<f32>,
}

/// The file before encoding, so a test can change one thing in it.
#[derive(Clone, Debug, PartialEq)]
pub struct TinyModel {
    pub meta: Vec<(&'static str, Meta)>,
    pub weights: Vec<Weight>,
}

/// SplitMix64. Integer only, so every platform draws the same values.
struct Rng(u64);

impl Rng {
    /// Uniform in `[-1, 1)`, a multiple of 2^-23, exact in `f32`.
    fn uniform(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 40) as f32 / (1u32 << 23) as f32 - 1.0
    }

    /// Values in `[centre - spread, centre + spread)`.
    fn weight(&mut self, name: String, dims: &[u64], centre: f32, spread: f32) -> Weight {
        let len: u64 = dims.iter().product();
        Weight {
            name,
            dims: dims.to_vec(),
            data: (0..len).map(|_| centre + spread * self.uniform()).collect(),
        }
    }
}

impl TinyModel {
    pub fn new() -> Self {
        let meta = vec![
            ("general.architecture", Meta::Str("llama")),
            ("general.name", Meta::Str("scribe-tiny-f32")),
            ("llama.block_count", Meta::U32(N_LAYER as u32)),
            ("llama.context_length", Meta::U32(N_CTX as u32)),
            ("llama.embedding_length", Meta::U32(N_EMBD as u32)),
            ("llama.feed_forward_length", Meta::U32(N_FF as u32)),
            ("llama.attention.head_count", Meta::U32(N_HEAD as u32)),
            ("llama.attention.head_count_kv", Meta::U32(N_HEAD_KV as u32)),
            ("llama.attention.key_length", Meta::U32(HEAD_DIM as u32)),
            ("llama.attention.value_length", Meta::U32(HEAD_DIM as u32)),
            (
                "llama.attention.layer_norm_rms_epsilon",
                Meta::F32(1.0 / 1024.0),
            ),
            ("llama.rope.freq_base", Meta::F32(500.0)),
            ("llama.vocab_size", Meta::U32(N_VOCAB as u32)),
            ("tokenizer.ggml.model", Meta::Str("no_vocab")),
        ];

        // Spreads keep activations near 1. Q and K are larger, so the softmax
        // is far from uniform and depends on the RoPE angles.
        let (q, kv) = (N_HEAD * HEAD_DIM, N_HEAD_KV * HEAD_DIM);
        let mut rng = Rng(SEED);
        let mut weights =
            vec![rng.weight("token_embd.weight".into(), &[N_EMBD, N_VOCAB], 0.0, 1.0)];
        for i in 0..N_LAYER {
            for (part, dims, centre, spread) in [
                ("attn_norm", &[N_EMBD][..], 1.0, 0.5),
                ("attn_q", &[N_EMBD, q], 0.0, 0.25),
                ("attn_k", &[N_EMBD, kv], 0.0, 0.25),
                ("attn_v", &[N_EMBD, kv], 0.0, 0.25),
                ("attn_output", &[q, N_EMBD], 0.0, 0.25),
                ("ffn_norm", &[N_EMBD], 1.0, 0.5),
                ("ffn_gate", &[N_EMBD, N_FF], 0.0, 0.25),
                ("ffn_up", &[N_EMBD, N_FF], 0.0, 0.25),
                ("ffn_down", &[N_FF, N_EMBD], 0.0, 0.125),
            ] {
                weights.push(rng.weight(format!("blk.{i}.{part}.weight"), dims, centre, spread));
            }
        }
        weights.push(rng.weight("output_norm.weight".into(), &[N_EMBD], 1.0, 0.5));
        weights.push(rng.weight("output.weight".into(), &[N_EMBD, N_VOCAB], 0.0, 0.25));
        TinyModel { meta, weights }
    }

    /// Encodes the model as GGUF v3.
    pub fn to_gguf(&self) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend(3u32.to_le_bytes());
        out.extend((self.weights.len() as u64).to_le_bytes());
        out.extend((self.meta.len() as u64).to_le_bytes());
        for (key, value) in &self.meta {
            string(&mut out, key);
            match value {
                Meta::U32(v) => {
                    out.extend(4u32.to_le_bytes());
                    out.extend(v.to_le_bytes());
                }
                Meta::F32(v) => {
                    out.extend(6u32.to_le_bytes());
                    out.extend(v.to_le_bytes());
                }
                Meta::Str(v) => {
                    out.extend(8u32.to_le_bytes());
                    string(&mut out, v);
                }
            }
        }
        let mut offset = 0;
        for w in &self.weights {
            string(&mut out, &w.name);
            out.extend((w.dims.len() as u32).to_le_bytes());
            for d in &w.dims {
                out.extend(d.to_le_bytes());
            }
            out.extend(0u32.to_le_bytes()); // GGML_TYPE_F32
            out.extend((offset as u64).to_le_bytes());
            offset += (w.data.len() * 4).next_multiple_of(ALIGNMENT);
        }
        for w in &self.weights {
            out.resize(out.len().next_multiple_of(ALIGNMENT), 0);
            out.extend(w.data.iter().flat_map(|v| v.to_le_bytes()));
        }
        out.resize(out.len().next_multiple_of(ALIGNMENT), 0);
        out
    }
}

fn string(out: &mut Vec<u8>, s: &str) {
    out.extend((s.len() as u64).to_le_bytes());
    out.extend(s.as_bytes());
}
