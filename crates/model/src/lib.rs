//! Model config, weights and forward pass. The KV cache is not built yet.
//!
//! [`ModelConfig`] describes `llama`, `qwen2` and `qwen3` files and checks
//! their tensors from the header alone. [`Model::load`] runs that check and
//! then reads the weights, for F32 `llama` files only. [`Model::forward`]
//! recomputes the whole sequence and returns the logits of every position.
//! Anything in the file that this code does not implement is an error, because
//! ignoring it would give wrong numbers without a crash.
#![forbid(unsafe_code)]

mod config;
mod error;
mod forward;
mod tensors;
mod weights;

#[cfg(test)]
mod tests;

pub use config::{Architecture, ModelConfig};
pub use error::{Error, Result};
pub use forward::Activation;
pub use weights::Model;
