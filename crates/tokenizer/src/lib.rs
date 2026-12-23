//! BPE (later SentencePiece) tokenizer and chat templates.
//!
//! Built so far: loading the vocabulary of a GGUF file, cutting a text at
//! special tokens, and splitting the text between them into words.
//! [`Tokenizer::from_gguf`] reads the metadata, [`Vocab::partition`] cuts a
//! text, [`pre_tokenize`] splits it, and [`Bpe`] has the merge ranks. The merge
//! loop that turns the words into ids is not built.
//!
//! The rules are those of llama.cpp at the commit in `tools/llama.cpp/PIN`.
//! `docs/tokenizer.md` lists them, and where Scribe is stricter.
#![forbid(unsafe_code)]

mod bpe;
mod error;
mod metadata;
mod partition;
mod pre_tokenize;
mod special;
mod unicode;
mod unicode_data;
mod vocab;

pub use bpe::{Bpe, Merge, PreTokenizer};
pub use error::Error;
pub use partition::Fragment;
pub use pre_tokenize::pre_tokenize;
pub use vocab::{Attributes, Vocab};

use gguf::Gguf;

/// The tokenizer of one model.
///
/// It owns its data and does not borrow the file.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum Tokenizer {
    /// Byte-level BPE, `tokenizer.ggml.model` = `gpt2`.
    Bpe(Bpe),
}

impl Tokenizer {
    /// Reads the tokenizer from a file's metadata. The file is untrusted.
    pub fn from_gguf(gguf: &Gguf<'_>) -> Result<Self, Error> {
        match metadata::string(gguf, "tokenizer.ggml.model")? {
            None => Err(Error::MissingKey("tokenizer.ggml.model")),
            Some("gpt2") => Bpe::load(gguf).map(Tokenizer::Bpe),
            Some("llama") => Err(Error::SentencePieceNotSupported),
            Some(name) => Err(Error::UnsupportedModel(name.to_owned())),
        }
    }

    /// The part that every kind of tokenizer has.
    pub fn vocab(&self) -> &Vocab {
        match self {
            Tokenizer::Bpe(bpe) => bpe.vocab(),
        }
    }
}
