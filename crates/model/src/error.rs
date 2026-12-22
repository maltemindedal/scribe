//! Why a model did not load or run.

use std::fmt;

use gguf::GgmlType;
use kernels::scalar::DequantizeError;

use crate::Architecture;

pub type Result<T> = std::result::Result<T, Error>;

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
    NoTokens,
    TooManyTokens {
        count: usize,
        n_ctx: usize,
    },
    TokenOutOfRange {
        position: usize,
        id: u32,
        n_vocab: usize,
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
            Error::NoTokens => write!(f, "there are no token ids"),
            Error::TooManyTokens { count, n_ctx } => {
                write!(f, "{count} tokens do not fit the context of {n_ctx}")
            }
            Error::TokenOutOfRange {
                position,
                id,
                n_vocab,
            } => write!(
                f,
                "token id {id} at position {position} is outside the vocabulary of {n_vocab}"
            ),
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
