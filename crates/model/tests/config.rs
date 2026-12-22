//! The config and the tensor check, on headers with the metadata and shapes
//! of the pinned models. The headers were written from the cards in
//! `crates/gguf/tests/golden/`, so these tests need no model file. The tensor
//! data is zeros that nothing reads.

#![allow(
    clippy::unwrap_used,
    clippy::panic,
    reason = "test code: a failed unwrap is the test failing"
)]

use std::io::Write;

use gguf::{GgmlType, Gguf, GgufFile};
use kernels::scalar::RopePairing;
use model::{Architecture, Error, Model, ModelConfig};

use Meta::{F32, Numbers, Str, Tokens, U32};

#[derive(Clone, Copy)]
enum Meta {
    U32(u32),
    F32(f32),
    Str(&'static str),
    /// A string array of this length. Only its length matters here.
    Tokens(usize),
    /// A `u32` array of this length.
    Numbers(usize),
}

#[derive(Clone)]
struct Tensor {
    name: String,
    dims: Vec<u64>,
    ty: GgmlType,
}

/// A GGUF header before encoding, so a test can change one thing in it.
#[derive(Clone)]
struct Header {
    meta: Vec<(&'static str, Meta)>,
    tensors: Vec<Tensor>,
}

impl Header {
    /// `layer` lists the tensors of one block. One-dimensional tensors are
    /// F32, and the others have type `ty`.
    fn new(
        ty: GgmlType,
        meta: &[(&'static str, Meta)],
        globals: &[(&str, &[u64])],
        n_layer: usize,
        layer: &[(&str, &[u64])],
    ) -> Self {
        let blocks =
            (0..n_layer).flat_map(|i| layer.iter().map(move |(n, d)| (format!("blk.{i}.{n}"), *d)));
        let tensors = globals
            .iter()
            .map(|(n, d)| ((*n).to_owned(), *d))
            .chain(blocks)
            .map(|(name, dims)| Tensor {
                name,
                dims: dims.to_vec(),
                ty: if dims.len() == 1 { GgmlType::F32 } else { ty },
            })
            .collect();
        Header {
            meta: meta.to_vec(),
            tensors,
        }
    }

    fn set(mut self, key: &str, value: Meta) -> Self {
        self.meta.iter_mut().find(|(k, _)| *k == key).unwrap().1 = value;
        self
    }

    fn with(mut self, key: &'static str, value: Meta) -> Self {
        assert!(self.meta.iter().all(|(k, _)| *k != key), "{key}");
        self.meta.push((key, value));
        self
    }

    fn without(mut self, key: &str) -> Self {
        let before = self.meta.len();
        self.meta.retain(|(k, _)| *k != key);
        assert_eq!(self.meta.len(), before - 1, "{key}");
        self
    }

    fn add(mut self, name: &str, dims: &[u64]) -> Self {
        self.tensors.push(Tensor {
            name: name.into(),
            dims: dims.to_vec(),
            ty: GgmlType::F32,
        });
        self
    }

    fn remove(mut self, name: &str) -> Self {
        let before = self.tensors.len();
        self.tensors.retain(|t| t.name != name);
        assert_eq!(self.tensors.len(), before - 1, "{name}");
        self
    }

    /// The same file with two blocks and 320 tokens, for tests that write it
    /// many times. The full Qwen3 file has 639 MB.
    fn small(mut self) -> Self {
        for (key, value) in &mut self.meta {
            if key.ends_with(".block_count") {
                *value = U32(2);
            } else if *key == "tokenizer.ggml.tokens" {
                *value = Tokens(320);
            }
        }
        self.tensors.retain(|t| {
            !t.name.starts_with("blk.")
                || t.name.starts_with("blk.0.")
                || t.name.starts_with("blk.1.")
        });
        for t in &mut self.tensors {
            if ["token_embd.weight", "output.weight"].contains(&t.name.as_str()) {
                t.dims[1] = 320;
            }
        }
        self
    }

    /// The file up to the tensor data, and the size of that data.
    fn encode(&self) -> (Vec<u8>, usize) {
        fn string(out: &mut Vec<u8>, s: &str) {
            out.extend((s.len() as u64).to_le_bytes());
            out.extend(s.as_bytes());
        }
        let mut out = b"GGUF".to_vec();
        out.extend(3u32.to_le_bytes());
        out.extend((self.tensors.len() as u64).to_le_bytes());
        out.extend((self.meta.len() as u64).to_le_bytes());
        for (key, value) in &self.meta {
            string(&mut out, key);
            match *value {
                U32(v) => {
                    out.extend(4u32.to_le_bytes());
                    out.extend(v.to_le_bytes());
                }
                F32(v) => {
                    out.extend(6u32.to_le_bytes());
                    out.extend(v.to_le_bytes());
                }
                Str(v) => {
                    out.extend(8u32.to_le_bytes());
                    string(&mut out, v);
                }
                Tokens(n) => {
                    out.extend(9u32.to_le_bytes());
                    out.extend(8u32.to_le_bytes());
                    out.extend((n as u64).to_le_bytes());
                    // `n` empty strings, each one a zero length.
                    out.resize(out.len() + 8 * n, 0);
                }
                Numbers(n) => {
                    out.extend(9u32.to_le_bytes());
                    out.extend(4u32.to_le_bytes());
                    out.extend((n as u64).to_le_bytes());
                    out.resize(out.len() + 4 * n, 0);
                }
            }
        }
        let mut offset = 0u64;
        for t in &self.tensors {
            string(&mut out, &t.name);
            out.extend((t.dims.len() as u32).to_le_bytes());
            for d in &t.dims {
                out.extend(d.to_le_bytes());
            }
            out.extend(t.ty.id().to_le_bytes());
            out.extend(offset.to_le_bytes());
            let elements: u64 = t.dims.iter().product();
            let size = elements / t.ty.block_size() * t.ty.type_size();
            offset += size.next_multiple_of(32);
        }
        out.resize(out.len().next_multiple_of(32), 0);
        (out, offset as usize)
    }

    fn to_gguf(&self) -> Vec<u8> {
        let (header, data) = self.encode();
        // Much faster than `resize` in a debug build.
        #[expect(clippy::disallowed_methods, reason = "the test sets the size")]
        let mut file = vec![0; header.len() + data];
        file[..header.len()].copy_from_slice(&header);
        file
    }

    /// The config depends on the names of the tensors and not on their sizes,
    /// so this writes one element for each.
    fn config(&self) -> Result<ModelConfig, Error> {
        let mut h = self.clone();
        for t in &mut h.tensors {
            (t.dims, t.ty) = (vec![1], GgmlType::F32);
        }
        ModelConfig::from_gguf(&Gguf::parse(&h.to_gguf()).unwrap())
    }

    /// Checks the tensors of this file against `config`.
    fn check(&self, config: &ModelConfig) -> Result<(), Error> {
        config.check_tensors(&Gguf::parse(&self.to_gguf()).unwrap())
    }

    /// Reads the config from this file and checks its own tensors.
    fn check_own(&self) -> Result<(), Error> {
        self.check(&self.config()?)
    }
}

fn stories260k() -> Header {
    Header::new(
        GgmlType::F32,
        &[
            ("tokenizer.ggml.tokens", Tokens(512)),
            ("tokenizer.ggml.model", Str("llama")),
            ("general.architecture", Str("llama")),
            ("llama.context_length", U32(128)),
            ("llama.embedding_length", U32(64)),
            ("llama.feed_forward_length", U32(172)),
            ("llama.attention.head_count", U32(8)),
            ("llama.attention.head_count_kv", U32(4)),
            ("llama.block_count", U32(5)),
            ("llama.rope.dimension_count", U32(8)),
            ("llama.attention.layer_norm_rms_epsilon", F32(1e-5)),
        ],
        &[
            ("token_embd.weight", &[64, 512]),
            ("output_norm.weight", &[64]),
            ("output.weight", &[64, 512]),
        ],
        5,
        &[
            ("attn_q.weight", &[64, 64]),
            ("attn_k.weight", &[64, 32]),
            ("attn_v.weight", &[64, 32]),
            ("attn_output.weight", &[64, 64]),
            ("attn_norm.weight", &[64]),
            ("ffn_gate.weight", &[64, 172]),
            ("ffn_down.weight", &[172, 64]),
            ("ffn_up.weight", &[64, 172]),
            ("ffn_norm.weight", &[64]),
        ],
    )
}

fn smollm2_135m() -> Header {
    Header::new(
        GgmlType::Q8_0,
        &[
            ("general.architecture", Str("llama")),
            ("llama.block_count", U32(30)),
            ("llama.context_length", U32(8192)),
            ("llama.embedding_length", U32(576)),
            ("llama.feed_forward_length", U32(1536)),
            ("llama.attention.head_count", U32(9)),
            ("llama.attention.head_count_kv", U32(3)),
            ("llama.rope.freq_base", F32(100_000.0)),
            ("llama.attention.layer_norm_rms_epsilon", F32(1e-5)),
            ("llama.vocab_size", U32(49_152)),
            ("llama.rope.dimension_count", U32(64)),
            ("tokenizer.ggml.model", Str("gpt2")),
            ("tokenizer.ggml.tokens", Tokens(49_152)),
        ],
        &[
            ("token_embd.weight", &[576, 49_152]),
            ("output_norm.weight", &[576]),
        ],
        30,
        &[
            ("attn_norm.weight", &[576]),
            ("ffn_down.weight", &[1536, 576]),
            ("ffn_gate.weight", &[576, 1536]),
            ("ffn_up.weight", &[576, 1536]),
            ("ffn_norm.weight", &[576]),
            ("attn_k.weight", &[576, 192]),
            ("attn_output.weight", &[576, 576]),
            ("attn_q.weight", &[576, 576]),
            ("attn_v.weight", &[576, 192]),
        ],
    )
}

fn qwen3_0_6b() -> Header {
    Header::new(
        GgmlType::Q8_0,
        &[
            ("general.architecture", Str("qwen3")),
            ("qwen3.block_count", U32(28)),
            ("qwen3.context_length", U32(40_960)),
            ("qwen3.embedding_length", U32(1024)),
            ("qwen3.feed_forward_length", U32(3072)),
            ("qwen3.attention.head_count", U32(16)),
            ("qwen3.attention.head_count_kv", U32(8)),
            ("qwen3.rope.freq_base", F32(1_000_000.0)),
            ("qwen3.attention.layer_norm_rms_epsilon", F32(1e-6)),
            ("qwen3.attention.key_length", U32(128)),
            ("qwen3.attention.value_length", U32(128)),
            ("tokenizer.ggml.model", Str("gpt2")),
            ("tokenizer.ggml.tokens", Tokens(151_936)),
        ],
        &[
            ("output_norm.weight", &[1024]),
            ("token_embd.weight", &[1024, 151_936]),
        ],
        28,
        &[
            ("attn_k.weight", &[1024, 1024]),
            ("attn_k_norm.weight", &[128]),
            ("attn_norm.weight", &[1024]),
            ("attn_output.weight", &[2048, 1024]),
            ("attn_q.weight", &[1024, 2048]),
            ("attn_q_norm.weight", &[128]),
            ("attn_v.weight", &[1024, 1024]),
            ("ffn_down.weight", &[3072, 1024]),
            ("ffn_gate.weight", &[1024, 3072]),
            ("ffn_norm.weight", &[1024]),
            ("ffn_up.weight", &[1024, 3072]),
        ],
    )
}

/// Not a real model: no pinned file has this architecture.
fn small_qwen2() -> Header {
    Header::new(
        GgmlType::F32,
        &[
            ("general.architecture", Str("qwen2")),
            ("qwen2.block_count", U32(2)),
            ("qwen2.context_length", U32(256)),
            ("qwen2.embedding_length", U32(96)),
            ("qwen2.feed_forward_length", U32(160)),
            ("qwen2.attention.head_count", U32(6)),
            ("qwen2.attention.head_count_kv", U32(2)),
            ("qwen2.attention.layer_norm_rms_epsilon", F32(1e-6)),
            ("tokenizer.ggml.model", Str("gpt2")),
            ("tokenizer.ggml.tokens", Tokens(200)),
        ],
        &[
            ("token_embd.weight", &[96, 200]),
            ("output_norm.weight", &[96]),
        ],
        2,
        &[
            ("attn_norm.weight", &[96]),
            ("attn_q.weight", &[96, 96]),
            ("attn_q.bias", &[96]),
            ("attn_k.weight", &[96, 32]),
            ("attn_k.bias", &[32]),
            ("attn_v.weight", &[96, 32]),
            ("attn_v.bias", &[32]),
            ("attn_output.weight", &[96, 96]),
            ("ffn_norm.weight", &[96]),
            ("ffn_gate.weight", &[96, 160]),
            ("ffn_up.weight", &[96, 160]),
            ("ffn_down.weight", &[160, 96]),
        ],
    )
}

fn every_small_header() -> [Header; 4] {
    [
        stories260k().small(),
        smollm2_135m().small(),
        qwen3_0_6b().small(),
        small_qwen2().small(),
    ]
}

#[test]
fn stories260k_config() {
    let c = stories260k().config().unwrap();
    assert_eq!((c.q_dim(), c.kv_dim()), (64, 32));
    let want = ModelConfig {
        arch: Architecture::Llama,
        n_layer: 5,
        n_vocab: 512,
        n_embd: 64,
        n_ff: 172,
        n_head: 8,
        n_head_kv: 4,
        head_dim: 8,
        n_ctx: 128,
        rms_eps: 1e-5,
        rope_freq_base: 10_000.0,
        rope_pairing: RopePairing::Normal,
        has_qk_norm: false,
        has_qkv_bias: false,
        has_rope_freqs: false,
        tied_output: false,
    };
    assert_eq!(c, want);
}

#[test]
fn smollm2_135m_config() {
    let c = smollm2_135m().config().unwrap();
    assert_eq!((c.q_dim(), c.kv_dim()), (576, 192));
    let want = ModelConfig {
        arch: Architecture::Llama,
        n_layer: 30,
        n_vocab: 49_152,
        n_embd: 576,
        n_ff: 1536,
        n_head: 9,
        n_head_kv: 3,
        head_dim: 64,
        n_ctx: 8192,
        rms_eps: 1e-5,
        rope_freq_base: 100_000.0,
        rope_pairing: RopePairing::Normal,
        has_qk_norm: false,
        has_qkv_bias: false,
        has_rope_freqs: false,
        tied_output: true,
    };
    assert_eq!(c, want);
}

#[test]
fn qwen3_0_6b_config() {
    let c = qwen3_0_6b().config().unwrap();
    // The attention width is not the model width.
    assert_eq!((c.q_dim(), c.kv_dim()), (2048, 1024));
    let want = ModelConfig {
        arch: Architecture::Qwen3,
        n_layer: 28,
        n_vocab: 151_936,
        n_embd: 1024,
        n_ff: 3072,
        n_head: 16,
        n_head_kv: 8,
        head_dim: 128,
        n_ctx: 40_960,
        rms_eps: 1e-6,
        rope_freq_base: 1_000_000.0,
        rope_pairing: RopePairing::Neox,
        has_qk_norm: true,
        has_qkv_bias: false,
        has_rope_freqs: false,
        tied_output: true,
    };
    assert_eq!(c, want);
}

#[test]
fn qwen2_config() {
    let c = small_qwen2().config().unwrap();
    assert_eq!((c.arch, c.head_dim), (Architecture::Qwen2, 16));
    assert_eq!((c.q_dim(), c.kv_dim()), (96, 32));
    assert_eq!(c.rope_pairing, RopePairing::Neox);
    assert_eq!((c.has_qk_norm, c.has_qkv_bias), (false, true));
}

#[test]
fn absent_keys_have_llama_cpp_defaults() {
    let h = stories260k().without("llama.attention.head_count_kv");
    assert_eq!(h.config().unwrap().n_head_kv, 8);
    let h = stories260k().without("llama.rope.dimension_count");
    assert_eq!(h.config().unwrap().head_dim, 8);
    let h = qwen3_0_6b().without("qwen3.rope.freq_base");
    assert_eq!(h.config().unwrap().rope_freq_base, 10_000.0);
}

/// llama.cpp defaults each of the two lengths to `n_embd / n_head`. Neither
/// one defaults to the other.
#[test]
fn an_absent_key_or_value_length_does_not_follow_the_other() {
    for key in ["qwen3.attention.key_length", "qwen3.attention.value_length"] {
        let got = qwen3_0_6b().without(key).config();
        assert!(
            matches!(&got, Err(Error::BadValue { key, .. }) if key == "qwen3.attention.value_length"),
            "{got:?}"
        );
    }
    let h = qwen3_0_6b()
        .without("qwen3.attention.key_length")
        .without("qwen3.attention.value_length");
    assert_eq!(h.config().unwrap().head_dim, 64);
}

#[test]
fn the_vocabulary_size_is_the_token_count() {
    // As in llama.cpp, `vocab_size` counts only for a file with no tokenizer.
    let h = smollm2_135m().set("llama.vocab_size", U32(7));
    assert_eq!(h.config().unwrap().n_vocab, 49_152);
    let h = h.set("tokenizer.ggml.model", Str("no_vocab"));
    assert_eq!(h.config().unwrap().n_vocab, 7);
    let h = h.set("tokenizer.ggml.model", Str("none"));
    assert_eq!(h.config().unwrap().n_vocab, 7);

    // It is never taken from the embedding.
    let no_tokens = smollm2_135m().without("tokenizer.ggml.tokens");
    let no_size = smollm2_135m()
        .without("llama.vocab_size")
        .set("tokenizer.ggml.model", Str("no_vocab"));
    for (h, key) in [
        (no_tokens, "tokenizer.ggml.tokens"),
        (no_size, "llama.vocab_size"),
    ] {
        let got = h.config();
        assert!(
            matches!(&got, Err(Error::MissingKey(k)) if k == key),
            "{got:?}"
        );
    }
    for bad in [Tokens(0), U32(512), Numbers(512)] {
        let got = stories260k().set("tokenizer.ggml.tokens", bad).config();
        assert!(
            matches!(&got, Err(Error::BadValue { key, .. }) if key == "tokenizer.ggml.tokens"),
            "{got:?}"
        );
    }
}

#[test]
fn one_bad_value_is_an_error_that_names_the_key() {
    for (key, value) in [
        ("qwen3.block_count", U32(0)),
        ("qwen3.block_count", U32(513)),
        ("qwen3.block_count", U32(u32::MAX)),
        ("qwen3.context_length", U32(0)),
        ("qwen3.embedding_length", U32(0)),
        ("qwen3.feed_forward_length", U32(0)),
        ("qwen3.attention.head_count", U32(0)),
        ("qwen3.attention.head_count_kv", U32(0)),
        ("qwen3.attention.head_count_kv", U32(5)),
        ("qwen3.attention.key_length", U32(127)),
        ("qwen3.attention.value_length", U32(64)),
        ("qwen3.rope.freq_base", F32(f32::INFINITY)),
        ("qwen3.attention.layer_norm_rms_epsilon", F32(0.0)),
        ("general.architecture", U32(3)),
    ] {
        let got = qwen3_0_6b().set(key, value).config();
        assert!(
            matches!(&got, Err(Error::BadValue { key: k, .. }) if k == key),
            "{key}: {got:?}"
        );
    }
    let got = qwen3_0_6b()
        .with("qwen3.rope.dimension_count", U32(64))
        .config();
    assert!(
        matches!(&got, Err(Error::BadValue { key, .. }) if key == "qwen3.rope.dimension_count"),
        "{got:?}"
    );
    // 576 / 10 is not whole, and the file gives no key length.
    let got = smollm2_135m()
        .set("llama.attention.head_count", U32(10))
        .without("llama.attention.head_count_kv")
        .config();
    assert!(
        matches!(&got, Err(Error::BadValue { key, .. }) if key == "llama.attention.head_count"),
        "{got:?}"
    );
    // llama.cpp gives qwen2 a query width of `n_embd`, whatever the key length.
    let got = small_qwen2()
        .with("qwen2.attention.key_length", U32(32))
        .with("qwen2.attention.value_length", U32(32))
        .config();
    assert!(
        matches!(&got, Err(Error::BadValue { key, .. }) if key == "qwen2.attention.key_length"),
        "{got:?}"
    );
}

#[test]
fn an_attention_width_that_overflows_is_an_error() {
    let mut bytes = qwen3_0_6b().small().to_gguf();
    // Both lengths become u64 values: `16 * 2^60` does not fit.
    for key in ["qwen3.attention.key_length", "qwen3.attention.value_length"] {
        let at = bytes
            .windows(key.len())
            .position(|w| w == key.as_bytes())
            .unwrap()
            + key.len();
        bytes.splice(
            at..at + 8,
            [&10u32.to_le_bytes()[..], &(1u64 << 60).to_le_bytes()].concat(),
        );
    }
    // The splices moved the data by 8 bytes. Padding keeps the file valid.
    bytes.resize(bytes.len() + 32, 0);
    let got = ModelConfig::from_gguf(&Gguf::parse(&bytes).unwrap());
    assert!(
        matches!(&got, Err(Error::BadValue { key, reason })
            if key == "qwen3.attention.key_length" && reason.contains("too large")),
        "{got:?}"
    );
}

#[test]
fn an_unknown_architecture_is_named() {
    let got = stories260k()
        .set("general.architecture", Str("gemma3"))
        .config();
    assert!(
        matches!(&got, Err(Error::UnsupportedArchitecture(a)) if a == "gemma3"),
        "{got:?}"
    );
    let message = got.unwrap_err().to_string();
    assert_eq!(message, "architecture `gemma3` is not supported");
}

#[test]
fn metadata_that_changes_the_result_is_an_error() {
    for (header, key) in [
        (qwen3_0_6b(), "qwen3.rope.scaling.type"),
        (small_qwen2(), "qwen2.expert_count"),
        // llama.cpp then transforms the input of the named weights. No extra
        // tensor gives this away.
        (stories260k(), "prism.hadamard.version"),
        (qwen3_0_6b(), "prism.hadamard.version"),
        // The precision of the named weights' inputs, also for any architecture.
        (qwen3_0_6b(), "general.tensor_extra.name"),
    ] {
        let got = header.with(key, U32(1)).config();
        assert!(
            matches!(&got, Err(Error::UnsupportedKey(k)) if k == key),
            "{key}: {got:?}"
        );
    }
}

#[test]
fn intact_tensors_pass() {
    for h in every_small_header() {
        h.check_own().unwrap();
    }
}

/// All 48, 272 and 310 tensors at their real sizes. Each file is sparse and
/// mapped, so its data takes neither disk space nor memory.
#[test]
fn the_tensors_of_the_pinned_models_pass() {
    for (tag, h, count) in [
        ("stories260k", stories260k(), 48),
        ("smollm2", smollm2_135m(), 272),
        ("qwen3", qwen3_0_6b(), 310),
    ] {
        assert_eq!(h.tensors.len(), count, "{tag}");
        let path = format!(
            "{}/config-{tag}-{}.gguf",
            env!("CARGO_TARGET_TMPDIR"),
            std::process::id()
        );
        let (header, data) = h.encode();
        let mut file = std::fs::File::create(&path).unwrap();
        file.write_all(&header).unwrap();
        file.set_len((header.len() + data) as u64).unwrap();
        let mapped = GgufFile::map(&path).unwrap();
        std::fs::remove_file(&path).unwrap();

        let gguf = mapped.parsed().unwrap();
        let config = ModelConfig::from_gguf(&gguf).unwrap();
        config.check_tensors(&gguf).unwrap();
    }
}

#[test]
fn one_missing_tensor_is_named() {
    for h in every_small_header() {
        let config = h.config().unwrap();
        for i in 0..h.tensors.len() {
            let mut m = h.clone();
            let removed = m.tensors.remove(i).name;
            let got = m.check(&config);
            assert!(
                matches!(&got, Err(Error::MissingTensor(n)) if *n == removed),
                "{removed}: {got:?}"
            );
        }
    }
}

#[test]
fn one_wrong_shape_is_named() {
    let changes: [fn(&mut Vec<u64>); 3] = [
        |dims| *dims.last_mut().unwrap() += 1,
        |dims| dims.reverse(),
        |dims| dims.push(2),
    ];
    for h in every_small_header() {
        let config = h.config().unwrap();
        for i in 0..h.tensors.len() {
            for change in changes {
                let mut m = h.clone();
                let before = m.tensors[i].dims.clone();
                change(&mut m.tensors[i].dims);
                let t = &m.tensors[i];
                if t.dims == before {
                    continue; // The transpose of a square matrix.
                }
                match m.check(&config) {
                    Err(Error::TensorShape {
                        name,
                        expected,
                        actual,
                    }) => assert_eq!((&name, &expected, &actual), (&t.name, &before, &t.dims)),
                    other => panic!("{}: {other:?}", t.name),
                }
            }
        }
    }
}

#[test]
fn one_wrong_type_is_named() {
    for h in every_small_header() {
        let config = h.config().unwrap();
        for i in 0..h.tensors.len() {
            // Norms and biases are F32 in every file llama.cpp writes. A
            // matrix is a float type or a block type `gguf` can hand out.
            let wrong = if h.tensors[i].dims.len() == 1 {
                vec![GgmlType::F16, GgmlType::Q8_0, GgmlType::I32]
            } else {
                vec![GgmlType::I32, GgmlType::F64, GgmlType::Q8_1]
            };
            for ty in wrong {
                let mut m = h.clone();
                if !m.tensors[i].dims[0].is_multiple_of(ty.block_size()) {
                    continue; // The parser rejects half a block.
                }
                m.tensors[i].ty = ty;
                let got = m.check(&config);
                assert!(
                    matches!(&got, Err(Error::TensorType { name, actual, .. })
                        if *name == m.tensors[i].name && *actual == ty),
                    "{}: {got:?}",
                    m.tensors[i].name
                );
            }
        }
    }
}

#[test]
fn matrices_may_have_any_type_gguf_loads() {
    for ty in [GgmlType::F16, GgmlType::Bf16, GgmlType::Q4_0, GgmlType::Q4K] {
        let mut h = qwen3_0_6b().small();
        for t in h.tensors.iter_mut().filter(|t| t.dims.len() == 2) {
            t.ty = ty;
        }
        h.check_own().unwrap();
    }
}

/// One hyperparameter changes and the tensors do not.
#[test]
fn a_hyperparameter_that_disagrees_with_the_tensors_is_an_error() {
    for (key, value, tensor, expected) in [
        (
            "qwen3.embedding_length",
            U32(2048),
            "token_embd.weight",
            [2048, 320],
        ),
        (
            "tokenizer.ggml.tokens",
            Tokens(319),
            "token_embd.weight",
            [1024, 319],
        ),
        (
            "qwen3.attention.head_count",
            U32(32),
            "blk.0.attn_q.weight",
            [1024, 4096],
        ),
        (
            "qwen3.attention.head_count_kv",
            U32(4),
            "blk.0.attn_k.weight",
            [1024, 512],
        ),
        (
            "qwen3.feed_forward_length",
            U32(3073),
            "blk.0.ffn_gate.weight",
            [1024, 3073],
        ),
    ] {
        match qwen3_0_6b().small().set(key, value).check_own() {
            Err(Error::TensorShape {
                name, expected: e, ..
            }) => assert_eq!((name.as_str(), &e[..]), (tensor, &expected[..]), "{key}"),
            other => panic!("{key}: {other:?}"),
        }
    }

    let small = || qwen3_0_6b().small();
    let got = small().set("qwen3.block_count", U32(1)).check_own();
    assert!(
        matches!(&got, Err(Error::UnexpectedTensor(n)) if n.starts_with("blk.1.")),
        "{got:?}"
    );
    // The number of layers in the metadata must not size an allocation.
    for n_layer in [3, 512] {
        let got = small().set("qwen3.block_count", U32(n_layer)).check_own();
        assert!(
            matches!(&got, Err(Error::MissingTensor(n)) if n.starts_with("blk.2.")),
            "{got:?}"
        );
    }
}

#[test]
fn an_unexpected_tensor_is_named() {
    for (header, name, dims) in [
        (stories260k(), "blk.0.attn_q.bias", 64),
        (stories260k(), "blk.0.attn_q_norm.weight", 8),
        (qwen3_0_6b(), "blk.0.attn_q.bias", 2048),
        (small_qwen2(), "blk.1.attn_output.bias", 96),
        // llama.cpp reads the frequency factors only for `llama`.
        (qwen3_0_6b(), "rope_freqs.weight", 64),
    ] {
        let got = header.small().add(name, &[dims]).check_own();
        assert!(
            matches!(&got, Err(Error::UnexpectedTensor(n)) if n == name),
            "{got:?}"
        );
    }
}

#[test]
fn rope_freqs_are_recorded_and_checked() {
    let h = stories260k().add("rope_freqs.weight", &[4]);
    let config = h.config().unwrap();
    assert!(config.has_rope_freqs);
    h.check(&config).unwrap();
    let got = stories260k().add("rope_freqs.weight", &[8]).check(&config);
    assert!(
        matches!(&got, Err(Error::TensorShape { name, expected, .. })
            if name == "rope_freqs.weight" && *expected == [4]),
        "{got:?}"
    );
    assert!(
        qwen3_0_6b()
            .add("rope_freqs.weight", &[64])
            .config()
            .unwrap()
            .has_rope_freqs
    );
}

/// GGUF has no key for tying. The three architectures read a file without
/// `output.weight` as a tied model, as llama.cpp does, so a config read from
/// such a file cannot tell that the tensor was lost. A config that says
/// untied can.
#[test]
fn a_model_that_should_be_untied_needs_its_output_tensor() {
    let untied = stories260k().config().unwrap();
    let cut = stories260k().remove("output.weight");
    let got = cut.check(&untied);
    assert!(
        matches!(&got, Err(Error::MissingTensor(n)) if n == "output.weight"),
        "{got:?}"
    );
    assert!(cut.config().unwrap().tied_output);
    cut.check_own().unwrap();
}

/// The first shard of an untied model may lack only `output.weight`. Read
/// alone it would look tied.
#[test]
fn one_shard_of_a_model_is_an_error() {
    let shard = |count| {
        let h = stories260k().remove("output.weight");
        h.with("split.count", U32(count))
    };
    let got = Model::load(&shard(2).to_gguf());
    assert!(
        matches!(&got, Err(Error::BadValue { key, .. }) if key == "split.count"),
        "{got:?}"
    );
    // llama.cpp's merge tool leaves a 0 behind.
    for whole in [0, 1] {
        assert!(shard(whole).config().is_ok());
    }
}

#[test]
fn a_model_that_should_be_tied_must_not_have_an_output_tensor() {
    for (h, dims) in [
        (smollm2_135m().small(), [576, 320]),
        (qwen3_0_6b().small(), [1024, 320]),
    ] {
        let tied = h.config().unwrap();
        let extra = h.add("output.weight", &dims);
        let got = extra.check(&tied);
        assert!(
            matches!(&got, Err(Error::UnexpectedTensor(n)) if n == "output.weight"),
            "{got:?}"
        );
        assert!(!extra.config().unwrap().tied_output);
        extra.check_own().unwrap();
    }
}

/// Valid files the forward pass would compute wrongly.
#[test]
fn a_model_the_pass_cannot_run_does_not_load() {
    let h = small_qwen2();
    h.check_own().unwrap();
    let got = Model::load(&h.to_gguf());
    assert!(
        matches!(&got, Err(Error::CannotRun(Architecture::Qwen2))),
        "{got:?}"
    );

    // Every type of a mixed file that the pass does not run, once each.
    let mut h = qwen3_0_6b().small();
    for (i, t) in h.tensors.iter_mut().enumerate() {
        if t.dims.len() == 2 {
            let types = [GgmlType::Q4K, GgmlType::Q8_0, GgmlType::Q6K, GgmlType::F16];
            t.ty = types[i % types.len()];
        }
    }
    h.check_own().unwrap();
    let got = Model::load(&h.to_gguf());
    let Err(Error::CannotRunTypes(mut types)) = got else {
        panic!("{got:?}");
    };
    types.sort_by_key(|t| t.id());
    assert_eq!(types, [GgmlType::Q4K, GgmlType::Q6K]);

    let h = stories260k().add("rope_freqs.weight", &[4]);
    h.check_own().unwrap();
    let got = Model::load(&h.to_gguf());
    assert!(
        matches!(&got, Err(Error::UnexpectedTensor(n)) if n == "rope_freqs.weight"),
        "{got:?}"
    );
}
