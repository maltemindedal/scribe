//! The pass as it was before the KV cache: the whole sequence at once, every
//! result in a new buffer, K and V in the order of the positions. It uses the
//! scalar kernels, whatever those of the model are. The tests compare
//! [`Session`](crate::Session) with it.

use kernels::attention::{Running, attend};
use kernels::scalar::{dot, rms_norm, rope, rope_angles, rope_freqs, silu, softmax};
use kernels::{BlockQ8_0, Kernels};

use crate::forward::{kv_head, zeros};
use crate::matrix::{Input, Matrix};
use crate::weights::Layer;
use crate::{Model, ModelConfig};

/// How attention is computed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Attention {
    /// All scores of a row, then their softmax, then the sum. This differs from
    /// the pass in the last bits.
    Rows,
    /// The kernel of the pass, on K and V gathered for each head.
    Online,
}

/// The logits of every position of `ids`, from position 0.
pub(crate) fn recompute(model: &Model, ids: &[u32], how: Attention) -> Vec<f32> {
    let c = &model.config;
    let mut x = zeros(ids.len() * c.n_embd);
    for (&id, out) in ids.iter().zip(x.chunks_exact_mut(c.n_embd)) {
        model.token_embd.row(id as usize, out);
    }
    for layer in &model.layers {
        let delta = attention(c, layer, &x, how);
        add(&mut x, &delta);
        let delta = feed_forward(c, layer, &x);
        add(&mut x, &delta);
    }
    let x = norm_rows(c, &x, &model.output_norm);
    let output = model.output.as_ref().unwrap_or(&model.token_embd);
    apply(output, &x, c.n_embd, c.n_vocab)
}

fn attention(c: &ModelConfig, layer: &Layer, x: &[f32], how: Attention) -> Vec<f32> {
    let n = x.len() / c.n_embd;
    let (d, q_dim, kv_dim) = (c.head_dim, c.q_dim(), c.kv_dim());
    let x = norm_rows(c, x, &layer.attn_norm);
    let mut q = apply(&layer.attn_q, &x, c.n_embd, q_dim);
    let mut k = apply(&layer.attn_k, &x, c.n_embd, kv_dim);
    if let Some(norm) = &layer.qk_norm {
        q = norm_rows(c, &q, &norm.q);
        k = norm_rows(c, &k, &norm.k);
    }
    let v = apply(&layer.attn_v, &x, c.n_embd, kv_dim);
    let mut freqs = zeros(d / 2);
    rope_freqs(c.rope_freq_base, &mut freqs);
    let (mut cos, mut sin) = (zeros(d / 2), zeros(d / 2));
    for (rows, width) in [(&mut q, q_dim), (&mut k, kv_dim)] {
        for (position, row) in rows.chunks_exact_mut(width).enumerate() {
            rope_angles(position, &freqs, &mut cos, &mut sin);
            for head in row.chunks_exact_mut(d) {
                rope(head, &cos, &sin, c.rope_pairing);
            }
        }
    }

    let scale = 1.0 / (d as f32).sqrt();
    let mut mixed = zeros(n * q_dim);
    for h in 0..c.n_head {
        let kv = kv_head(h, c) * d;
        let gather = |rows: &[f32]| -> Vec<f32> {
            let mut head = Vec::new();
            for row in rows.chunks_exact(kv_dim) {
                head.extend_from_slice(&row[kv..kv + d]);
            }
            head
        };
        let (keys, values) = (gather(&k), gather(&v));
        for position in 0..n {
            let at = position * q_dim + h * d;
            let (query, out) = (&q[at..at + d], &mut mixed[at..at + d]);
            // Causal: a position sees itself and the ones before it.
            let past = (position + 1) * d;
            let (keys, values) = (&keys[..past], &values[..past]);
            if how == Attention::Online {
                let running = &mut [Running::default()];
                attend(Kernels::scalar(), query, keys, values, scale, running, out);
                continue;
            }
            let scores = keys.chunks_exact(d).map(|key| dot(query, key) * scale);
            let mut probs: Vec<f32> = scores.collect();
            softmax(&mut probs);
            for (p, value) in probs.iter().zip(values.chunks_exact(d)) {
                for (out, v) in out.iter_mut().zip(value) {
                    *out += p * v;
                }
            }
        }
    }
    apply(&layer.attn_output, &mixed, q_dim, c.n_embd)
}

fn feed_forward(c: &ModelConfig, layer: &Layer, x: &[f32]) -> Vec<f32> {
    let x = norm_rows(c, x, &layer.ffn_norm);
    let up = apply(&layer.ffn_up, &x, c.n_embd, c.n_ff);
    let mut hidden = apply(&layer.ffn_gate, &x, c.n_embd, c.n_ff);
    for (gate, up) in hidden.iter_mut().zip(&up) {
        *gate = silu(*gate) * up;
    }
    apply(&layer.ffn_down, &hidden, c.n_ff, c.n_embd)
}

/// `matrix` on each row of `x`, quantised for this matrix alone.
fn apply(matrix: &Matrix, x: &[f32], n_in: usize, n_out: usize) -> Vec<f32> {
    let mut blocks: Vec<BlockQ8_0> = zeros(x.len() / 32);
    let mut out = zeros(x.len() / n_in * n_out);
    let mut input = Input::new(x, n_in, Kernels::scalar(), &mut blocks);
    matrix.apply(&mut input, &mut out);
    out
}

fn norm_rows(c: &ModelConfig, x: &[f32], weight: &[f32]) -> Vec<f32> {
    let mut out = zeros(x.len());
    let width = weight.len();
    for (x, out) in x.chunks_exact(width).zip(out.chunks_exact_mut(width)) {
        rms_norm(x, weight, c.rms_eps, out);
    }
    out
}

fn add(x: &mut [f32], y: &[f32]) {
    for (x, y) in x.iter_mut().zip(y) {
        *x += y;
    }
}
