//! The keys and values of the positions a session has computed.

use crate::ModelConfig;
use crate::forward::zeros;

/// K after RoPE and V, for every layer. The buffers have their full size from
/// the start.
///
/// Within a layer they are `[kv_head][position][head_dim]`. So the past of one
/// KV head is one slice, which attention reads from front to back.
#[derive(Debug)]
pub(crate) struct KvCache {
    layers: Vec<Heads>,
    n_ctx: usize,
    head_dim: usize,
    /// The positions that are complete in every layer. What is stored after
    /// them is not read.
    len: usize,
}

#[derive(Debug)]
struct Heads {
    k: Vec<f32>,
    v: Vec<f32>,
}

impl KvCache {
    pub fn new(config: &ModelConfig, n_ctx: usize) -> Self {
        let len = config.kv_dim() * n_ctx;
        let heads = |_| Heads {
            k: zeros(len),
            v: zeros(len),
        };
        KvCache {
            layers: (0..config.n_layer).map(heads).collect(),
            n_ctx,
            head_dim: config.head_dim,
            len: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn n_ctx(&self) -> usize {
        self.n_ctx
    }

    /// Changes which positions count as complete.
    pub fn set_len(&mut self, len: usize) {
        self.len = len;
    }

    /// Stores rows of all KV heads, one row per position, from position `pos0`.
    pub fn store(&mut self, layer: usize, pos0: usize, k: &[f32], v: &[f32]) {
        let (n_ctx, d) = (self.n_ctx, self.head_dim);
        let Heads { k: keys, v: values } = &mut self.layers[layer];
        for (rows, cached) in [(k, keys), (v, values)] {
            let n_head = cached.len() / (n_ctx * d);
            for (i, head) in rows.chunks_exact(d).enumerate() {
                let (row, kv_head) = (i / n_head, i % n_head);
                let at = (kv_head * n_ctx + pos0 + row) * d;
                cached[at..at + d].copy_from_slice(head);
            }
        }
    }

    /// K and V of one KV head at the first `n` positions.
    pub fn head(&self, layer: usize, kv_head: usize, n: usize) -> (&[f32], &[f32]) {
        let (n_ctx, d) = (self.n_ctx, self.head_dim);
        let Heads { k, v } = &self.layers[layer];
        // The end is inside this head, because `n` is at most `n_ctx`.
        let past = kv_head * n_ctx * d..(kv_head * n_ctx + n) * d;
        (&k[past.clone()], &v[past])
    }

    #[cfg(test)]
    pub fn bytes(&self) -> usize {
        let layers = self.layers.iter();
        layers
            .map(|l| size_of_val(&l.k[..]) + size_of_val(&l.v[..]))
            .sum()
    }
}
