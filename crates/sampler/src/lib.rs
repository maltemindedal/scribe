//! Logit processing and token sampling.
//!
//! [`Sampler`] turns one row of logits into a token id. [`StopMatcher`] ends
//! the text at a stop string. Each request owns one of each.
//!
//! The chain is logit bias, penalties, top-k, top-p, min-p, temperature, draw.
//! This is llama.cpp's default chain without the stages Scribe leaves out. The
//! truncations see probabilities at temperature 1. The rules follow
//! `src/llama-sampler.cpp` at the revision in `tools/llama.cpp/PIN`, with
//! these differences:
//!
//! - The generator is SplitMix64, so a seed gives other tokens than there.
//! - Equal logits rank by the lower id. llama.cpp leaves their order open.
//! - A token with probability 0 is never drawn. llama.cpp can return the first
//!   candidate when its generator returns exactly 0.
//! - Values outside a parameter's range are errors, not another way to turn a
//!   stage off.
//!
//! After construction, neither type allocates, except that
//! [`StopMatcher::push`] and [`StopMatcher::finish`] append to a `String` of
//! the caller. The tests check that the buffers are never regrown. They cannot
//! see a temporary allocation: that takes a counting global allocator, which
//! needs `unsafe` (#27).
#![forbid(unsafe_code)]

mod candidates;
mod error;
mod rng;
mod sampler;
mod stop;

pub use error::Error;
pub use sampler::{MAX_PENALTY_LAST_N, Params, Sampler};
pub use stop::StopMatcher;
