//! What a process may hold, and what it will hold. Everything here is
//! arithmetic: it runs before the memory is allocated.

use std::fmt;

use gguf::{GgmlType, Gguf};
use kernels::BlockQ8_0;
use kernels::attention::Running;

use crate::{Error, ModelConfig, Result};

/// The sizes a [`Session`](crate::Session) is made for, and the memory of the
/// process it runs in.
///
/// The last four are memory that this crate does not allocate, so the caller
/// has to say how much it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// Positions of the KV cache. 2,048 by default. A model whose own context
    /// is shorter gets that.
    pub n_ctx: usize,
    /// The most tokens computed at once. A longer input is split. 512 by
    /// default. It sizes the scratch buffers and does not change the result.
    pub n_batch: usize,
    /// Rows of logits that one call can return. 1 by default.
    pub logit_rows: usize,
    /// Bytes the whole process may take. 8 GiB by default. It is a fixed number
    /// and not what the machine has free, so the same start is refused or
    /// accepted every time.
    pub max_bytes: u64,
    /// The bytes of the model file, while the caller has them in memory next to
    /// the weights. 0 by default. They can be dropped once the model is loaded.
    pub file: u64,
    /// The tokenizer. 0 by default: nothing that runs a model has one yet.
    pub tokenizer: u64,
    /// Waiting requests and their results. 0 by default: there are no queues yet.
    pub queues: u64,
    /// Everything else: the program, its stacks, the allocator and the tables
    /// of the file. 64 MiB by default.
    pub headroom: u64,
}

impl Default for Limits {
    fn default() -> Self {
        Limits {
            n_ctx: 2048,
            n_batch: 512,
            logit_rows: 1,
            max_bytes: 8 << 30,
            file: 0,
            tokenizer: 0,
            queues: 0,
            headroom: 64 << 20,
        }
    }
}

impl Limits {
    /// These limits with the counts no larger than `config` allows.
    pub(crate) fn capped(&self, config: &ModelConfig) -> Result<Limits> {
        for (name, value) in [
            ("n_ctx", self.n_ctx),
            ("n_batch", self.n_batch),
            ("logit_rows", self.logit_rows),
        ] {
            if value == 0 {
                return Err(Error::ZeroLimit(name));
            }
        }
        let n_ctx = self.n_ctx.min(config.n_ctx);
        Ok(Limits {
            n_ctx,
            n_batch: self.n_batch.min(n_ctx),
            logit_rows: self.logit_rows.min(n_ctx),
            ..*self
        })
    }
}

/// The bytes of a process with one [`Session`](crate::Session), by part.
///
/// They are what is asked for. The system hands out most of the KV cache only
/// when a position is first written, so a short run takes less.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Budget {
    /// See [`Limits::file`].
    pub file: u64,
    /// The weights as the model holds them: Q8_0 in its blocks, and everything
    /// else in `f32`.
    pub weights: u64,
    /// `2 * n_layer * n_head_kv * head_dim * n_ctx` values of `f32`.
    pub cache: u64,
    /// The buffers for one chunk of `n_batch` tokens.
    pub scratch: u64,
    pub logits: u64,
    pub tokenizer: u64,
    pub queues: u64,
    pub headroom: u64,
}

/// A product, unless it overflows.
fn product(factors: &[usize]) -> Option<u64> {
    let mut factors = factors.iter();
    factors.try_fold(1u64, |n, &f| n.checked_mul(u64::try_from(f).ok()?))
}

fn sum(parts: &[Option<u64>]) -> Option<u64> {
    parts
        .iter()
        .try_fold(0u64, |n, part| n.checked_add((*part)?))
}

impl Budget {
    /// The budget for a model with `config` whose weights take `weights` bytes
    /// ([`weight_bytes`] or [`Model::weight_bytes`](crate::Model::weight_bytes)).
    ///
    /// # Errors
    ///
    /// - [`Error::ZeroLimit`] when a count in `limits` is 0.
    /// - [`Error::MemoryOverflow`] when the size of one part overflows.
    /// - [`Error::MemoryLimit`] when the total is above [`Limits::max_bytes`],
    ///   or above `isize::MAX`, which no allocation can pass.
    pub fn new(config: &ModelConfig, weights: u64, limits: &Limits) -> Result<Budget> {
        let c = config;
        let Limits {
            n_ctx,
            n_batch,
            logit_rows,
            ..
        } = limits.capped(c)?;
        const F32: usize = size_of::<f32>();
        let part =
            |part, count, bytes: Option<u64>| bytes.ok_or(Error::MemoryOverflow { part, count });

        let heads = [2 * F32, c.n_layer, c.n_head_kv, c.head_dim, n_ctx];
        let cache = part("KV cache", n_ctx, product(&heads))?;

        // The fields of `Scratch`, in its order. A test compares the two.
        let widest = c
            .n_embd
            .max(c.n_ff)
            .max(c.n_head.saturating_mul(c.head_dim));
        let scratch = sum(&[
            product(&[3 * F32, n_batch, c.n_embd]),
            product(&[2 * F32, n_batch, c.n_head, c.head_dim]),
            product(&[2 * F32, n_batch, c.n_head_kv, c.head_dim]),
            product(&[3 * F32, n_batch, c.n_ff]),
            product(&[size_of::<BlockQ8_0>(), n_batch, widest / 32]),
            product(&[F32, c.head_dim]),
            product(&[F32, c.head_dim / 2]),
            product(&[size_of::<Running>(), c.n_head]),
        ]);
        let scratch = part("scratch", n_batch, scratch)?;
        let logits = product(&[F32, logit_rows, c.n_vocab]);
        let budget = Budget {
            file: limits.file,
            weights,
            cache,
            scratch,
            logits: part("logits", logit_rows, logits)?,
            tokenizer: limits.tokenizer,
            queues: limits.queues,
            headroom: limits.headroom,
        };
        // No allocation can be larger than `isize::MAX`, so no sum of them is
        // of use above it. A sum that overflows is over every limit.
        let max_bytes = limits.max_bytes.min(isize::MAX as u64);
        if budget.total() > max_bytes {
            return Err(Error::MemoryLimit { budget, max_bytes });
        }
        Ok(budget)
    }

    fn parts(&self) -> [(&'static str, u64); 8] {
        [
            ("file", self.file),
            ("weights", self.weights),
            ("KV cache", self.cache),
            ("scratch", self.scratch),
            ("logits", self.logits),
            ("tokenizer", self.tokenizer),
            ("queues", self.queues),
            ("headroom", self.headroom),
        ]
    }

    /// The sum of the parts, or `u64::MAX` when it overflows.
    pub fn total(&self) -> u64 {
        sum(&self.parts().map(|(_, bytes)| Some(bytes))).unwrap_or(u64::MAX)
    }
}

/// The total in bytes, and every part that is not 0.
impl fmt::Display for Budget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} bytes", self.total())?;
        let parts = self.parts().into_iter().filter(|(_, bytes)| *bytes > 0);
        for (i, (name, bytes)) in parts.enumerate() {
            write!(f, "{}{name} {bytes}", if i == 0 { " (" } else { ", " })?;
        }
        write!(f, ")")
    }
}

/// The bytes that [`Model::load`](crate::Model::load) will hold for the weights
/// of `gguf`. It reads only the header.
pub fn weight_bytes(gguf: &Gguf) -> u64 {
    let bytes = gguf.tensors().iter().map(|t| match t.ggml_type {
        GgmlType::F16 | GgmlType::Bf16 => t.n_elements().saturating_mul(4),
        _ => t.size,
    });
    // A sum that saturates is over every limit.
    bytes.fold(0, u64::saturating_add)
}
