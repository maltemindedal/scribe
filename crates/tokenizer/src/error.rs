//! Why a file's tokenizer did not load, and why ids did not decode.

use std::fmt;

#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    MissingKey(&'static str),
    WrongType {
        key: &'static str,
        expected: &'static str,
    },
    /// `tokenizer.ggml.model` names a kind that Scribe does not know.
    UnsupportedModel(String),
    /// `tokenizer.ggml.model` is `llama`
    /// ([#18](https://github.com/maltemindedal/scribe/issues/18)).
    SentencePieceNotSupported,
    /// `tokenizer.ggml.pre` is not one of the [`PreTokenizer`](crate::PreTokenizer)
    /// names. Another pre-tokenizer would give other ids.
    UnsupportedPreTokenizer(String),
    /// llama.cpp strips whitespace beside the special tokens of this model,
    /// and Scribe does not.
    StripsWhitespace {
        key: &'static str,
        value: String,
    },
    /// An array does not have one element per token.
    ArrayLength {
        key: &'static str,
        len: u64,
        n_tokens: usize,
    },
    DuplicateToken {
        text: String,
        first: u32,
        second: u32,
    },
    NulInToken {
        id: u32,
    },
    TokenOutOfRange {
        key: &'static str,
        id: u32,
        n_tokens: usize,
    },
    /// A merge is not two texts with one space between them.
    MalformedMerge {
        index: usize,
        text: String,
    },
    /// The left part, the right part or the result of a merge is not a token.
    UnknownMergeToken {
        index: usize,
        text: String,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::MissingKey(key) => write!(f, "metadata key `{key}` is missing"),
            Error::WrongType { key, expected } => {
                write!(f, "metadata key `{key}` is not {expected}")
            }
            Error::UnsupportedModel(name) => {
                write!(f, "tokenizer model `{name}` is not supported")
            }
            Error::SentencePieceNotSupported => {
                write!(f, "SentencePiece tokenizers are not supported yet")
            }
            Error::UnsupportedPreTokenizer(name) => {
                write!(f, "pre-tokenizer `{name}` is not supported")
            }
            Error::StripsWhitespace { key, value } => write!(
                f,
                "`{key}` is `{value}`: stripping whitespace beside special tokens is not supported"
            ),
            Error::ArrayLength { key, len, n_tokens } => {
                write!(f, "`{key}` has {len} elements for {n_tokens} tokens")
            }
            Error::DuplicateToken {
                text,
                first,
                second,
            } => write!(f, "tokens {first} and {second} are both {text:?}"),
            Error::NulInToken { id } => write!(f, "the text of token {id} has a NUL byte"),
            Error::TokenOutOfRange { key, id, n_tokens } => {
                write!(f, "`{key}` is {id}, outside the vocabulary of {n_tokens}")
            }
            Error::MalformedMerge { index, text } => {
                write!(f, "merge {index} is not two parts and one space: {text:?}")
            }
            Error::UnknownMergeToken { index, text } => {
                write!(f, "merge {index} needs {text:?}, which is not a token")
            }
        }
    }
}

impl std::error::Error for Error {}

/// An id that is not in the vocabulary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnknownToken {
    /// Where the id is in the list.
    pub position: usize,
    pub id: u32,
    pub n_tokens: usize,
}

impl fmt::Display for UnknownToken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "token {} at position {} is outside the vocabulary of {}",
            self.id, self.position, self.n_tokens
        )
    }
}

impl std::error::Error for UnknownToken {}
