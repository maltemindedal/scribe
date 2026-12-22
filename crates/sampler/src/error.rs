//! Why a request or its logits were refused.

use std::fmt;

#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    /// The vocabulary is empty, or its ids do not fit `u32`.
    VocabSize(usize),
    /// A parameter is NaN or outside its documented range.
    InvalidParameter {
        name: &'static str,
        value: f32,
    },
    /// `penalty_last_n` is above [`MAX_PENALTY_LAST_N`](crate::MAX_PENALTY_LAST_N).
    PenaltyLastN(usize),
    TokenOutOfRange {
        id: u32,
        n_vocab: usize,
    },
    /// The logits are not one row of the vocabulary.
    LogitCount {
        expected: usize,
        actual: usize,
    },
    /// A logit is NaN or +infinity, either in the input or after the logit
    /// bias and the penalties.
    InvalidLogit {
        id: u32,
    },
    /// Every token is masked or has a logit of -infinity.
    NoCandidates,
    /// An empty stop string would match before any text.
    EmptyStopString,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::VocabSize(n) => write!(f, "a vocabulary of {n} tokens is not supported"),
            Error::InvalidParameter { name, value } => {
                write!(f, "`{name}` is out of range: {value}")
            }
            Error::PenaltyLastN(n) => write!(
                f,
                "`penalty_last_n` is {n}, the maximum is {}",
                crate::MAX_PENALTY_LAST_N
            ),
            Error::TokenOutOfRange { id, n_vocab } => {
                write!(f, "token id {id} is outside the vocabulary of {n_vocab}")
            }
            Error::LogitCount { expected, actual } => {
                write!(f, "got {actual} logits for a vocabulary of {expected}")
            }
            Error::InvalidLogit { id } => {
                write!(f, "the logit of token {id} is NaN or +infinity")
            }
            Error::NoCandidates => write!(f, "no token can be sampled"),
            Error::EmptyStopString => write!(f, "a stop string is empty"),
        }
    }
}

impl std::error::Error for Error {}
