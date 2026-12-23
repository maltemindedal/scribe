//! The pass over one chunk of tokens, on one thread. Between the matrix products
//! everything is `f32`. The vector operations in `f32` are those of
//! [`Model::kernels`]. The products with Q8_0 matrices, the RoPE angles and a few
//! steps of attention are scalar.

use kernels::attention::{Running, attend};
use kernels::scalar::{rope_angles, rope_freqs};
use kernels::{BlockQ8_0, Kernels};

use crate::cache::KvCache;
use crate::matrix::Input;
use crate::weights::Layer;
use crate::{Model, ModelConfig};

/// One intermediate result, under the name llama.cpp gives it.
#[derive(Clone, Copy, Debug)]
pub struct Activation<'a> {
    /// The name without the layer, such as `l_out`.
    pub name: &'static str,
    /// `None` for results after the last layer.
    pub layer: Option<usize>,
    /// Dimensions in ggml order: `ne[0]` varies fastest. After the last layer
    /// there are only the rows whose logits are wanted.
    pub ne: [usize; 4],
    pub data: &'a [f32],
}

/// Maps a query head to the KV head it reads. Consecutive query heads share
/// one. It is a parameter of the pass so that a test can run the wrong map.
pub(crate) type KvHead = fn(h: usize, config: &ModelConfig) -> usize;

pub(crate) fn kv_head(h: usize, config: &ModelConfig) -> usize {
    h / (config.n_head / config.n_head_kv)
}

/// The buffers of a pass, for the most rows it can have. `Budget::new` computes
/// their size.
#[derive(Debug)]
pub(crate) struct Scratch {
    /// The residual stream, its norm, and what a layer half adds to it.
    x: Vec<f32>,
    normed: Vec<f32>,
    delta: Vec<f32>,
    q: Vec<f32>,
    mixed: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    hidden: Vec<f32>,
    /// The activation of a Q8_0 product.
    blocks: Vec<BlockQ8_0>,
    /// One head before its QK-norm, and later the cosines and sines of one
    /// position.
    head: Vec<f32>,
    /// The RoPE frequencies. They never change.
    freqs: Vec<f32>,
    running: Vec<Running>,
}

impl Scratch {
    pub fn new(c: &ModelConfig, n_batch: usize) -> Self {
        let rows = |width: usize| zeros(n_batch * width);
        let widest = c.n_embd.max(c.n_ff).max(c.q_dim());
        let mut freqs = zeros(c.head_dim / 2);
        rope_freqs(c.rope_freq_base, &mut freqs);
        Scratch {
            x: rows(c.n_embd),
            normed: rows(c.n_embd),
            delta: rows(c.n_embd),
            q: rows(c.q_dim()),
            mixed: rows(c.q_dim()),
            k: rows(c.kv_dim()),
            v: rows(c.kv_dim()),
            gate: rows(c.n_ff),
            up: rows(c.n_ff),
            hidden: rows(c.n_ff),
            blocks: zeros(n_batch * (widest / 32)),
            head: zeros(c.head_dim),
            freqs,
            running: zeros(c.n_head),
        }
    }

    #[cfg(test)]
    pub fn bytes(&self) -> usize {
        let floats = [
            &self.x,
            &self.normed,
            &self.delta,
            &self.q,
            &self.mixed,
            &self.k,
            &self.v,
            &self.gate,
            &self.up,
            &self.hidden,
            &self.head,
            &self.freqs,
        ];
        let floats: usize = floats.iter().map(|v| size_of_val(&v[..])).sum();
        floats + size_of_val(&self.blocks[..]) + size_of_val(&self.running[..])
    }
}

/// Runs `tokens` at the positions after those in `cache`, and writes the logits
/// of the last `logits.len() / n_vocab` of them. It stores their K and V in
/// `cache`, whose length the caller then changes.
pub(crate) fn run(
    model: &Model,
    kv_head: KvHead,
    tokens: &[u32],
    cache: &mut KvCache,
    s: &mut Scratch,
    logits: &mut [f32],
    trace: &mut impl FnMut(Activation),
) {
    let (c, kernels) = (&model.config, model.kernels);
    let n = tokens.len();
    let x = &mut s.x[..n * c.n_embd];
    for (&id, out) in tokens.iter().zip(x.chunks_exact_mut(c.n_embd)) {
        model.token_embd.row(id as usize, out);
    }
    for (i, layer) in model.layers.iter().enumerate() {
        let mut trace = |name, ne: [usize; 3], data: &[f32]| {
            trace(Activation {
                name,
                layer: Some(i),
                ne: [ne[0], ne[1], ne[2], 1],
                data,
            })
        };
        attention(model, i, layer, kv_head, n, cache, s, &mut trace);
        kernels.axpy(1.0, &s.delta[..n * c.n_embd], &mut s.x[..n * c.n_embd]);
        trace("ffn_inp", [c.n_embd, n, 1], &s.x[..n * c.n_embd]);
        feed_forward(model, layer, n, s, &mut trace);
        kernels.axpy(1.0, &s.delta[..n * c.n_embd], &mut s.x[..n * c.n_embd]);
        trace("l_out", [c.n_embd, n, 1], &s.x[..n * c.n_embd]);
    }

    let rows = logits.len() / c.n_vocab;
    if rows == 0 {
        return;
    }
    let mut end = |name, width, data: &[f32]| {
        trace(Activation {
            name,
            layer: None,
            ne: [width, rows, 1, 1],
            data,
        })
    };
    let x = &s.x[(n - rows) * c.n_embd..n * c.n_embd];
    let normed = &mut s.normed[..rows * c.n_embd];
    norm_rows(kernels, x, &model.output_norm, c.rms_eps, normed);
    end("result_norm", c.n_embd, normed);
    let output = model.output.as_ref().unwrap_or(&model.token_embd);
    let mut input = Input::new(normed, c.n_embd, kernels, &mut s.blocks);
    output.apply(&mut input, logits);
    end("result_output", c.n_vocab, logits);
}

/// Writes what attention adds to the rows in `s.x` to `s.delta`.
#[expect(
    clippy::too_many_arguments,
    reason = "the state of a pass, by its owner"
)]
fn attention(
    model: &Model,
    i: usize,
    layer: &Layer,
    kv_head: KvHead,
    n: usize,
    cache: &mut KvCache,
    s: &mut Scratch,
    trace: &mut impl FnMut(&'static str, [usize; 3], &[f32]),
) {
    let (c, kernels) = (&model.config, model.kernels);
    let (d, q_dim, kv_dim) = (c.head_dim, c.q_dim(), c.kv_dim());
    let pos0 = cache.len();
    let normed = &mut s.normed[..n * c.n_embd];
    let (q, mixed) = (&mut s.q[..n * q_dim], &mut s.mixed[..n * q_dim]);
    let (k, v) = (&mut s.k[..n * kv_dim], &mut s.v[..n * kv_dim]);
    let delta = &mut s.delta[..n * c.n_embd];

    norm_rows(
        kernels,
        &s.x[..n * c.n_embd],
        &layer.attn_norm,
        c.rms_eps,
        normed,
    );
    trace("attn_norm", [c.n_embd, n, 1], normed);
    let mut input = Input::new(normed, c.n_embd, kernels, &mut s.blocks);
    layer.attn_q.apply(&mut input, q);
    layer.attn_k.apply(&mut input, k);
    layer.attn_v.apply(&mut input, v);
    if let Some(norm) = &layer.qk_norm {
        // One weight of a head's width, shared by the heads. Before RoPE.
        trace("Qcur_proj", [d, c.n_head, n], q);
        norm_heads(kernels, q, &norm.q, c.rms_eps, &mut s.head);
        trace("Qcur_normed", [d, c.n_head, n], q);
        trace("Kcur_proj", [d, c.n_head_kv, n], k);
        norm_heads(kernels, k, &norm.k, c.rms_eps, &mut s.head);
        trace("Kcur_normed", [d, c.n_head_kv, n], k);
    }
    // Every head at a position turns by the same angles.
    let (cos, sin) = s.head.split_at_mut(d / 2);
    let rows = q.chunks_exact_mut(q_dim).zip(k.chunks_exact_mut(kv_dim));
    for ((q, k), position) in rows.zip(pos0..) {
        rope_angles(position, &s.freqs, cos, sin);
        for head in q.chunks_exact_mut(d).chain(k.chunks_exact_mut(d)) {
            kernels.rope(head, cos, sin, c.rope_pairing);
        }
    }
    trace("Qcur", [d, c.n_head, n], q);
    trace("Kcur", [d, c.n_head_kv, n], k);
    trace("Vcur", [d, c.n_head_kv, n], v);
    cache.store(i, pos0, k, v);

    let factor = 1.0 / (d as f32).sqrt();
    let mut first = 0;
    while first < c.n_head {
        // The query heads that share a KV head read it together.
        let kv = kv_head(first, c);
        let shares = |h: &usize| kv_head(*h, c) == kv;
        let count = (first..c.n_head).take_while(shares).count();
        let heads = first * d..(first + count) * d;
        let rows = q.chunks_exact(q_dim).zip(mixed.chunks_exact_mut(q_dim));
        for (row, (q, out)) in rows.enumerate() {
            // Causal: a position sees itself and the ones before it.
            let (keys, values) = cache.head(i, kv, pos0 + row + 1);
            let (q, out) = (&q[heads.clone()], &mut out[heads.clone()]);
            let running = &mut s.running[..count];
            attend(kernels, q, keys, values, factor, running, out);
        }
        first += count;
    }
    trace("kqv_out", [q_dim, n, 1], mixed);
    let mut input = Input::new(mixed, q_dim, kernels, &mut s.blocks);
    layer.attn_output.apply(&mut input, delta);
    trace("attn_out", [c.n_embd, n, 1], delta);
}

/// Writes what the feed-forward half adds to the rows in `s.x` to `s.delta`.
fn feed_forward(
    model: &Model,
    layer: &Layer,
    n: usize,
    s: &mut Scratch,
    trace: &mut impl FnMut(&'static str, [usize; 3], &[f32]),
) {
    let (c, kernels) = (&model.config, model.kernels);
    let normed = &mut s.normed[..n * c.n_embd];
    let (gate, up) = (&mut s.gate[..n * c.n_ff], &mut s.up[..n * c.n_ff]);
    let hidden = &mut s.hidden[..n * c.n_ff];
    let delta = &mut s.delta[..n * c.n_embd];

    norm_rows(
        kernels,
        &s.x[..n * c.n_embd],
        &layer.ffn_norm,
        c.rms_eps,
        normed,
    );
    trace("ffn_norm", [c.n_embd, n, 1], normed);
    let mut input = Input::new(normed, c.n_embd, kernels, &mut s.blocks);
    layer.ffn_up.apply(&mut input, up);
    trace("ffn_up", [c.n_ff, n, 1], up);
    layer.ffn_gate.apply(&mut input, gate);
    trace("ffn_gate", [c.n_ff, n, 1], gate);
    kernels.swiglu(gate, up, hidden);
    trace("ffn_swiglu", [c.n_ff, n, 1], hidden);
    let mut input = Input::new(hidden, c.n_ff, kernels, &mut s.blocks);
    layer.ffn_down.apply(&mut input, delta);
    trace("ffn_out", [c.n_embd, n, 1], delta);
}

/// Normalises each row of the length of `weight`.
fn norm_rows(kernels: &Kernels, x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let width = weight.len();
    for (x, out) in x.chunks_exact(width).zip(out.chunks_exact_mut(width)) {
        kernels.rms_norm(x, weight, eps, out);
    }
}

/// Normalises each head in place. `head` is a buffer of a head's width.
fn norm_heads(kernels: &Kernels, rows: &mut [f32], weight: &[f32], eps: f32, head: &mut [f32]) {
    for out in rows.chunks_exact_mut(weight.len()) {
        head.copy_from_slice(out);
        kernels.rms_norm(head, weight, eps, out);
    }
}

/// The only way this crate allocates by size.
#[expect(
    clippy::disallowed_methods,
    reason = "a tensor is in memory already, and Budget::new accepts the size of every other buffer first"
)]
pub(crate) fn zeros<T: Clone + Default>(len: usize) -> Vec<T> {
    vec![T::default(); len]
}
