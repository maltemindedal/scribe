//! One sequence of tokens that runs through a model.

use crate::budget::{Budget, Limits};
use crate::cache::KvCache;
use crate::forward::{self, Activation, KvHead, Scratch, kv_head, zeros};
use crate::{ForwardError, Model, Result};

/// The positions of a call whose logits are wanted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputRows {
    /// None, which skips the output matrix.
    None,
    /// The last one, which is all that choosing the next token needs.
    Last,
    /// Every one, in order.
    All,
}

/// The state of one sequence: its KV cache, and the buffers a pass computes in.
///
/// The weights are borrowed and never change, so a model can have several
/// sessions. Every buffer has its full size from the start. After
/// [`new`](Self::new), a pass does not allocate.
#[derive(Debug)]
pub struct Session<'m> {
    model: &'m Model,
    budget: Budget,
    n_batch: usize,
    logit_rows: usize,
    cache: KvCache,
    scratch: Scratch,
    logits: Vec<f32>,
    /// A test can put the wrong map here.
    pub(crate) kv_head: KvHead,
}

impl<'m> Session<'m> {
    /// An empty sequence.
    ///
    /// # Errors
    ///
    /// Those of [`Budget::new`], before anything is allocated.
    pub fn new(model: &'m Model, limits: &Limits) -> Result<Self> {
        let c = &model.config;
        let budget = Budget::new(c, model.weight_bytes(), limits)?;
        let limits = limits.capped(c)?;
        Ok(Session {
            model,
            budget,
            n_batch: limits.n_batch,
            logit_rows: limits.logit_rows,
            cache: KvCache::new(c, limits.n_ctx),
            scratch: Scratch::new(c, limits.n_batch),
            logits: zeros(limits.logit_rows * c.n_vocab),
            kv_head,
        })
    }

    pub fn model(&self) -> &'m Model {
        self.model
    }

    /// The memory this session was accepted with.
    pub fn budget(&self) -> &Budget {
        &self.budget
    }

    /// The number of positions in the cache. The next call starts here.
    pub fn len(&self) -> usize {
        self.cache.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The most positions the cache can hold: [`Limits::n_ctx`], or the context
    /// of the model if that is shorter.
    pub fn n_ctx(&self) -> usize {
        self.cache.n_ctx()
    }

    /// Runs `tokens` at the positions from `pos0`, which has to be
    /// [`len`](Self::len). Returns `n_vocab` logits for each row that
    /// `logits_for` names.
    ///
    /// This is prefill and decoding: the result for a position has the same bits
    /// however the tokens before it were split over calls. Tokens beyond
    /// [`Limits::n_batch`] are run in chunks of that size.
    ///
    /// # Errors
    ///
    /// Those of [`check`](Self::check), which runs first. A refused call changes
    /// nothing.
    pub fn forward(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        logits_for: OutputRows,
    ) -> Result<&[f32], ForwardError> {
        self.forward_traced(tokens, pos0, logits_for, |_| ())
    }

    /// [`forward`](Self::forward), which also passes every intermediate result
    /// of every chunk to `trace`.
    ///
    /// Each result is a buffer the pass needs anyway, lent for the call. Nothing
    /// is copied or allocated for `trace`, and the compiler sees which closure it
    /// is, so `|_| ()` costs nothing.
    pub fn forward_traced(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        logits_for: OutputRows,
        mut trace: impl FnMut(Activation),
    ) -> Result<&[f32], ForwardError> {
        self.check(tokens, pos0, logits_for)?;
        let n_vocab = self.model.n_vocab();
        let wanted = match logits_for {
            OutputRows::None => 0,
            OutputRows::Last => 1,
            OutputRows::All => tokens.len(),
        };
        // The wanted rows are the last ones of the call.
        let (mut left, mut written) = (tokens.len(), 0);
        for chunk in tokens.chunks(self.n_batch) {
            left -= chunk.len();
            let rows = wanted.saturating_sub(left).min(chunk.len());
            let logits = &mut self.logits[written * n_vocab..][..rows * n_vocab];
            forward::run(
                self.model,
                self.kv_head,
                chunk,
                &mut self.cache,
                &mut self.scratch,
                logits,
                &mut trace,
            );
            written += rows;
            // Only now is the chunk complete in every layer.
            self.cache.set_len(self.cache.len() + chunk.len());
        }
        Ok(&self.logits[..written * n_vocab])
    }

    /// Whether [`forward`](Self::forward) can run with these arguments. It makes
    /// the same check first, so this is for a caller that prepares something in
    /// between.
    pub fn check(
        &self,
        tokens: &[u32],
        pos0: usize,
        logits_for: OutputRows,
    ) -> Result<(), ForwardError> {
        let (len, n_ctx, n_vocab) = (self.len(), self.n_ctx(), self.model.n_vocab());
        if tokens.is_empty() {
            return Err(ForwardError::NoTokens);
        }
        if pos0 != len {
            return Err(ForwardError::WrongPosition { pos0, len });
        }
        let count = tokens.len();
        if count > n_ctx - len {
            return Err(ForwardError::ContextFull { count, pos0, n_ctx });
        }
        if logits_for == OutputRows::All && count > self.logit_rows {
            return Err(ForwardError::TooManyRows {
                count,
                logit_rows: self.logit_rows,
            });
        }
        let known = |id: u32| usize::try_from(id).is_ok_and(|row| row < n_vocab);
        match tokens.iter().enumerate().find(|(_, id)| !known(**id)) {
            Some((i, &id)) => Err(ForwardError::TokenOutOfRange {
                position: pos0 + i,
                id,
                n_vocab,
            }),
            None => Ok(()),
        }
    }

    /// Forgets every position from `n` on, so that the next call starts at `n`.
    ///
    /// # Errors
    ///
    /// [`ForwardError::TruncatePastEnd`] when there are fewer than `n`. That
    /// changes nothing.
    pub fn kv_truncate(&mut self, n: usize) -> Result<(), ForwardError> {
        let len = self.len();
        if n > len {
            return Err(ForwardError::TruncatePastEnd { n, len });
        }
        self.cache.set_len(n);
        Ok(())
    }

    /// The bytes of the KV cache, the scratch buffers and the logits.
    #[cfg(test)]
    pub(crate) fn bytes(&self) -> [usize; 3] {
        let logits = size_of_val(&self.logits[..]);
        [self.cache.bytes(), self.scratch.bytes(), logits]
    }
}
