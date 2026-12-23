//! Model config, weights, forward pass and KV cache.
//!
//! [`ModelConfig`] describes `llama`, `qwen2` and `qwen3` files and checks
//! their tensors from the header alone. [`Model::load`] runs that check and
//! then copies the weights of a `llama` or `qwen3` file: Q8_0 matrices as they
//! are, everything else as `f32`.
//! A [`Session`] is one sequence that runs through a model.
//! [`Session::forward`] serves both prefill and decoding, and [`Budget`] has the
//! memory that this takes, before any of it is allocated.
//! Anything in the file that this code does not implement is an error, because
//! ignoring it would give wrong numbers without a crash.
#![forbid(unsafe_code)]

mod budget;
mod cache;
mod config;
mod error;
mod forward;
mod matrix;
mod session;
mod tensors;
mod weights;

#[cfg(test)]
mod kernels_tests;
#[cfg(test)]
mod q8_0_tests;
#[cfg(test)]
mod qwen3_tests;
#[cfg(test)]
mod recompute;
#[cfg(test)]
mod session_tests;
#[cfg(test)]
mod tests;

pub use budget::{Budget, Limits, weight_bytes};
pub use config::{Architecture, ModelConfig};
pub use error::{Error, ForwardError, Result};
pub use forward::Activation;
pub use session::{OutputRows, Session};
pub use weights::Model;
