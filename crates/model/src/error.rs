//! Why a model did not load, or why a session did not start or run.

use std::fmt;

use gguf::GgmlType;
use kernels::scalar::DequantizeError;

use crate::{Architecture, Budget};

pub type Result<T, E = Error> = std::result::Result<T, E>;

/// Why a model did not load or a session did not start.
#[derive(Debug)]
pub enum Error {
    /// The file is not a valid GGUF file.
    Gguf(gguf::Error),
    /// The file names an architecture Scribe does not know.
    UnsupportedArchitecture(String),
    /// The config and the tensors are valid, but the forward pass does not
    /// implement this architecture.
    CannotRun(Architecture),
    /// The same for these tensor types. Each is listed once, in file order.
    CannotRunTypes(Vec<GgmlType>),
    MissingKey(String),
    /// A metadata value has the wrong type, is out of range, or asks for
    /// something Scribe does not implement.
    BadValue {
        key: String,
        reason: &'static str,
    },
    /// A key that changes what the model computes and that Scribe does not read.
    UnsupportedKey(String),
    MissingTensor(String),
    /// Dimensions are in ggml order.
    TensorShape {
        name: String,
        expected: Vec<u64>,
        actual: Vec<u64>,
    },
    TensorType {
        name: String,
        actual: GgmlType,
        /// What the type has to be.
        expected: &'static str,
    },
    /// The bytes of a tensor do not decode to `f32`.
    Dequantize {
        name: String,
        error: DequantizeError,
    },
    /// A tensor the forward pass would ignore.
    UnexpectedTensor(String),
    /// This count of [`Limits`](crate::Limits) is 0.
    ZeroLimit(&'static str),
    /// A part of the memory, for `count` positions or rows, is larger than
    /// anything that can be allocated.
    MemoryOverflow {
        part: &'static str,
        count: usize,
    },
    /// The process would take more than its limit.
    MemoryLimit {
        budget: Budget,
        max_bytes: u64,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Gguf(e) => write!(f, "{e}"),
            Error::UnsupportedArchitecture(name) => {
                write!(f, "architecture `{name}` is not supported")
            }
            Error::CannotRun(arch) => {
                write!(f, "running `{}` models is not supported yet", arch.name())
            }
            Error::CannotRunTypes(types) => {
                let types: Vec<&str> = types.iter().map(|t| t.name()).collect();
                write!(
                    f,
                    "running tensors of type {} is not supported yet, only f32, f16, bf16 and q8_0",
                    types.join(", ")
                )
            }
            Error::MissingKey(key) => write!(f, "metadata key `{key}` is missing"),
            Error::BadValue { key, reason } => write!(f, "metadata key `{key}` {reason}"),
            Error::UnsupportedKey(key) => write!(f, "metadata key `{key}` is not supported"),
            Error::MissingTensor(name) => write!(f, "tensor `{name}` is missing"),
            Error::TensorShape {
                name,
                expected,
                actual,
            } => write!(
                f,
                "tensor `{name}` has shape {actual:?}, the config needs {expected:?}"
            ),
            Error::TensorType {
                name,
                actual,
                expected,
            } => write!(f, "tensor `{name}` is {actual:?}, it must be {expected}"),
            Error::Dequantize { name, error } => write!(f, "tensor `{name}`: {error}"),
            Error::UnexpectedTensor(name) => write!(f, "tensor `{name}` is not supported"),
            Error::ZeroLimit(name) => write!(f, "the limit `{name}` is 0"),
            Error::MemoryOverflow { part, count } => write!(
                f,
                "the {part} for {count} positions is larger than any memory"
            ),
            Error::MemoryLimit { budget, max_bytes } => {
                write!(f, "the limit is {max_bytes} bytes, and this needs {budget}")
            }
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Gguf(e) => Some(e),
            Error::Dequantize { error, .. } => Some(error),
            _ => None,
        }
    }
}

impl From<gguf::Error> for Error {
    fn from(e: gguf::Error) -> Self {
        Error::Gguf(e)
    }
}

/// Why a session refused a call. It is unchanged after each of these.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ForwardError {
    NoTokens,
    /// The tokens do not start where the cache ends. A larger `pos0` would leave
    /// a gap, and a smaller one would replace positions without
    /// [`kv_truncate`](crate::Session::kv_truncate).
    WrongPosition {
        pos0: usize,
        len: usize,
    },
    ContextFull {
        count: usize,
        pos0: usize,
        n_ctx: usize,
    },
    TokenOutOfRange {
        position: usize,
        id: u32,
        n_vocab: usize,
    },
    /// Logits for `count` rows do not fit the buffer
    /// ([`Limits::logit_rows`](crate::Limits::logit_rows)).
    TooManyRows {
        count: usize,
        logit_rows: usize,
    },
    /// Only `len` positions are there to keep.
    TruncatePastEnd {
        n: usize,
        len: usize,
    },
}

impl fmt::Display for ForwardError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ForwardError::NoTokens => write!(f, "there are no token ids"),
            ForwardError::WrongPosition { pos0, len } => write!(
                f,
                "the tokens start at position {pos0}, the cache ends at {len}"
            ),
            ForwardError::ContextFull { count, pos0, n_ctx } => write!(
                f,
                "{count} tokens from position {pos0} do not fit the context of {n_ctx}"
            ),
            ForwardError::TokenOutOfRange {
                position,
                id,
                n_vocab,
            } => write!(
                f,
                "token id {id} at position {position} is outside the vocabulary of {n_vocab}"
            ),
            ForwardError::TooManyRows { count, logit_rows } => write!(
                f,
                "logits for {count} positions do not fit the buffer of {logit_rows}"
            ),
            ForwardError::TruncatePastEnd { n, len } => {
                write!(f, "cannot keep {n} positions, the cache has {len}")
            }
        }
    }
}

impl std::error::Error for ForwardError {}
