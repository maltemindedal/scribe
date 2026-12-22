//! Model config, weights and forward pass. The KV cache is not built yet.
//!
//! [`Model::load`] reads an F32 `llama` GGUF. [`Model::forward`] recomputes
//! the whole sequence and returns the logits of every position. Anything in
//! the file that this code does not implement is an error, because ignoring
//! it would give wrong numbers without a crash.
#![forbid(unsafe_code)]

mod config;
mod error;
mod forward;
mod weights;

#[cfg(test)]
mod tests;

pub use config::ModelConfig;
pub use error::{Error, Result};
pub use forward::Activation;
pub use weights::Model;
