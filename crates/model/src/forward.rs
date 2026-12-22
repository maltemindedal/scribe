//! The `f32` forward pass: full recompute, one thread, no KV cache.

use kernels::scalar::{dot, matvec, rms_norm, rope, rope_freqs, silu, softmax};

use crate::weights::Layer;
use crate::{Error, Model, ModelConfig, Result};

/// One intermediate result, under the name llama.cpp gives it.
#[derive(Clone, Copy, Debug)]
pub struct Activation<'a> {
    /// The name without the layer, such as `l_out`.
    pub name: &'static str,
    /// `None` for results after the last layer.
    pub layer: Option<usize>,
    /// Dimensions in ggml order: `ne[0]` varies fastest.
    pub ne: [usize; 4],
    pub data: &'a [f32],
}

/// Maps a query head to the KV head it reads. Consecutive query heads share
/// one. It is a parameter of the pass so that a test can run the wrong map.
pub(crate) type KvHead = fn(h: usize, config: &ModelConfig) -> usize;

pub(crate) fn kv_head(h: usize, config: &ModelConfig) -> usize {
    h / (config.n_head / config.n_head_kv)
}

impl Model {
    /// Runs `ids` from position 0. Returns `n_vocab` logits per position, and
    /// passes every intermediate result to `trace`.
    ///
    /// Each result is a buffer the pass needs anyway, lent for the call. Nothing
    /// is copied or allocated for `trace`, and the compiler sees which closure it
    /// is, so `|_| ()` costs nothing.
    pub fn forward(&self, ids: &[u32], trace: impl FnMut(Activation)) -> Result<Vec<f32>> {
        self.forward_with(ids, kv_head, trace)
    }

    /// Whether [`forward`](Self::forward) can run `ids`. It makes the same check
    /// first, so this is for a caller that prepares something in between.
    pub fn check_ids(&self, ids: &[u32]) -> Result<()> {
        let c = &self.config;
        if ids.is_empty() {
            return Err(Error::NoTokens);
        }
        if ids.len() > c.n_ctx {
            return Err(Error::TooManyTokens {
                count: ids.len(),
                n_ctx: c.n_ctx,
            });
        }
        let known = |id: u32| usize::try_from(id).is_ok_and(|row| row < c.n_vocab);
        match ids.iter().enumerate().find(|(_, id)| !known(**id)) {
            Some((position, &id)) => Err(Error::TokenOutOfRange {
                position,
                id,
                n_vocab: c.n_vocab,
            }),
            None => Ok(()),
        }
    }

    pub(crate) fn forward_with(
        &self,
        ids: &[u32],
        kv_head: KvHead,
        mut trace: impl FnMut(Activation),
    ) -> Result<Vec<f32>> {
        self.check_ids(ids)?;
        let c = &self.config;
        let n = ids.len();
        let mut x = Vec::new();
        for &id in ids {
            x.extend_from_slice(&self.token_embd[id as usize * c.n_embd..][..c.n_embd]);
        }

        let mut freqs = zeros(c.head_dim / 2);
        rope_freqs(c.rope_freq_base, &mut freqs);
        for (i, layer) in self.layers.iter().enumerate() {
            let mut trace = |name, ne: [usize; 3], data: &[f32]| {
                trace(Activation {
                    name,
                    layer: Some(i),
                    ne: [ne[0], ne[1], ne[2], 1],
                    data,
                })
            };
            let attn_out = self.attention(layer, &x, &freqs, kv_head, &mut trace);
            add(&mut x, &attn_out);
            trace("ffn_inp", [c.n_embd, n, 1], &x);
            let ffn_out = self.feed_forward(layer, &x, &mut trace);
            add(&mut x, &ffn_out);
            trace("l_out", [c.n_embd, n, 1], &x);
        }

        let mut end = |name, width, data: &[f32]| {
            trace(Activation {
                name,
                layer: None,
                ne: [width, n, 1, 1],
                data,
            })
        };
        let x = self.norm_rows(&x, &self.output_norm);
        end("result_norm", c.n_embd, &x);
        let output = self.output.as_ref().unwrap_or(&self.token_embd);
        let logits = matvec_rows(output, &x, c.n_embd, c.n_vocab);
        end("result_output", c.n_vocab, &logits);
        Ok(logits)
    }

    fn attention(
        &self,
        layer: &Layer,
        x: &[f32],
        freqs: &[f32],
        kv_head: KvHead,
        trace: &mut impl FnMut(&'static str, [usize; 3], &[f32]),
    ) -> Vec<f32> {
        let c = &self.config;
        let n = x.len() / c.n_embd;
        let (d, q_dim, kv_dim) = (c.head_dim, c.q_dim(), c.kv_dim());

        let x = self.norm_rows(x, &layer.attn_norm);
        trace("attn_norm", [c.n_embd, n, 1], &x);
        let mut q = matvec_rows(&layer.attn_q, &x, c.n_embd, q_dim);
        let mut k = matvec_rows(&layer.attn_k, &x, c.n_embd, kv_dim);
        if let Some(norm) = &layer.qk_norm {
            // One weight of a head's width, shared by the heads. Before RoPE.
            trace("Qcur_proj", [d, c.n_head, n], &q);
            q = self.norm_rows(&q, &norm.q);
            trace("Qcur_normed", [d, c.n_head, n], &q);
            trace("Kcur_proj", [d, c.n_head_kv, n], &k);
            k = self.norm_rows(&k, &norm.k);
            trace("Kcur_normed", [d, c.n_head_kv, n], &k);
        }
        let v = matvec_rows(&layer.attn_v, &x, c.n_embd, kv_dim);
        for (rows, width) in [(&mut q, q_dim), (&mut k, kv_dim)] {
            for (position, row) in rows.chunks_exact_mut(width).enumerate() {
                for head in row.chunks_exact_mut(d) {
                    rope(head, position, freqs, c.rope_pairing);
                }
            }
        }
        trace("Qcur", [d, c.n_head, n], &q);
        trace("Kcur", [d, c.n_head_kv, n], &k);
        trace("Vcur", [d, c.n_head_kv, n], &v);

        let scale = 1.0 / (d as f32).sqrt();
        let mut mixed = zeros(n * q_dim);
        let mut probs = zeros(n);
        for (position, row) in mixed.chunks_exact_mut(q_dim).enumerate() {
            for (h, out) in row.chunks_exact_mut(d).enumerate() {
                let query = &q[position * q_dim + h * d..][..d];
                let kv = kv_head(h, c) * d;
                // Causal: a position sees itself and the ones before it.
                let probs = &mut probs[..=position];
                for (past, p) in probs.iter_mut().enumerate() {
                    *p = dot(query, &k[past * kv_dim + kv..][..d]) * scale;
                }
                softmax(probs);
                for (past, p) in probs.iter().enumerate() {
                    for (out, v) in out.iter_mut().zip(&v[past * kv_dim + kv..][..d]) {
                        *out += p * v;
                    }
                }
            }
        }
        trace("kqv_out", [q_dim, n, 1], &mixed);
        let out = matvec_rows(&layer.attn_output, &mixed, q_dim, c.n_embd);
        trace("attn_out", [c.n_embd, n, 1], &out);
        out
    }

    fn feed_forward(
        &self,
        layer: &Layer,
        x: &[f32],
        trace: &mut impl FnMut(&'static str, [usize; 3], &[f32]),
    ) -> Vec<f32> {
        let c = &self.config;
        let n = x.len() / c.n_embd;
        let x = self.norm_rows(x, &layer.ffn_norm);
        trace("ffn_norm", [c.n_embd, n, 1], &x);
        let up = matvec_rows(&layer.ffn_up, &x, c.n_embd, c.n_ff);
        trace("ffn_up", [c.n_ff, n, 1], &up);
        let mut hidden = matvec_rows(&layer.ffn_gate, &x, c.n_embd, c.n_ff);
        trace("ffn_gate", [c.n_ff, n, 1], &hidden);
        for (gate, up) in hidden.iter_mut().zip(&up) {
            *gate = silu(*gate) * up;
        }
        trace("ffn_swiglu", [c.n_ff, n, 1], &hidden);
        let out = matvec_rows(&layer.ffn_down, &hidden, c.n_ff, c.n_embd);
        trace("ffn_out", [c.n_embd, n, 1], &out);
        out
    }

    /// Normalises each row of the length of `weight`.
    fn norm_rows(&self, x: &[f32], weight: &[f32]) -> Vec<f32> {
        let mut out = zeros(x.len());
        let width = weight.len();
        for (x, out) in x.chunks_exact(width).zip(out.chunks_exact_mut(width)) {
            rms_norm(x, weight, self.config.rms_eps, out);
        }
        out
    }
}

/// The only way this crate allocates by size. `len` is a number of tokens, a
/// width of the weights, a product of the two, or the length of a tensor.
#[expect(
    clippy::disallowed_methods,
    reason = "the tokens and tensors are in memory, and check_tensors ties each width to a tensor"
)]
pub(crate) fn zeros(len: usize) -> Vec<f32> {
    vec![0.0; len]
}

/// Applies `w` to each row of `n_in` elements in `x`.
fn matvec_rows(w: &[f32], x: &[f32], n_in: usize, n_out: usize) -> Vec<f32> {
    let mut out = zeros(x.len() / n_in * n_out);
    for (x, out) in x.chunks_exact(n_in).zip(out.chunks_exact_mut(n_out)) {
        matvec(w, x, out);
    }
    out
}

fn add(x: &mut [f32], y: &[f32]) {
    for (x, y) in x.iter_mut().zip(y) {
        *x += y;
    }
}
