//! BPE (later SentencePiece) tokenizer and chat templates.
//!
//! Built so far: byte-level BPE. [`Tokenizer::from_gguf`] reads the vocabulary
//! of a GGUF file, [`Tokenizer::encode`] turns a text into ids and
//! [`Tokenizer::decode`] turns ids into bytes. The steps of `encode` are
//! [`Vocab::partition`], which cuts a text at special tokens, [`pre_tokenize`],
//! which splits the text between them into words, and the merges of [`Bpe`]
//! inside each word.
//!
//! The rules are those of llama.cpp at the commit in `tools/llama.cpp/PIN`.
//! `docs/tokenizer.md` lists them, and where Scribe is stricter.
#![forbid(unsafe_code)]

mod alphabet;
mod bpe;
mod error;
mod merge;
mod metadata;
mod partition;
mod pre_tokenize;
mod special;
mod unicode;
mod unicode_data;
mod vocab;

// The headers that the integration tests write, for the unit tests. That file
// names this crate as they do.
#[cfg(test)]
extern crate self as tokenizer;
#[cfg(test)]
#[path = "../tests/support/mod.rs"]
mod support;

pub use bpe::{Bpe, Merge, PreTokenizer};
pub use error::{Error, UnknownToken};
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

    /// The ids of a text, the same as those of llama.cpp's `llama_tokenize`.
    ///
    /// `add_special` puts the BOS token before the text and the EOS token after
    /// it, if [`Vocab::add_bos`] and [`Vocab::add_eos`] say so, and does not look
    /// whether the text has them already. `parse_special` finds control tokens
    /// in the text ([`Vocab::partition`]): leave it off for text from a user, who
    /// could otherwise end a chat turn by writing `<|im_end|>`.
    ///
    /// A byte that has no token in the vocabulary is silently left out, as in
    /// llama.cpp, and [`decode`](Self::decode) cannot give it back. Qwen3 has a
    /// token for every byte. SmolLM2 lacks 21, most of them control characters
    /// or bytes that no UTF-8 text has.
    pub fn encode(&self, text: &str, add_special: bool, parse_special: bool) -> Vec<u32> {
        let vocab = self.vocab();
        let mut ids = Vec::new();
        ids.extend(vocab.bos().filter(|_| add_special && vocab.add_bos()));
        for fragment in vocab.partition(text, parse_special) {
            match fragment {
                Fragment::Token(id) => ids.push(id),
                Fragment::Text(text) => match self {
                    Tokenizer::Bpe(bpe) => bpe.encode(text, &mut ids),
                },
            }
        }
        ids.extend(vocab.eos().filter(|_| add_special && vocab.add_eos()));
        ids
    }

    /// The bytes that the tokens stand for. They need not be UTF-8: a token can
    /// end inside a character.
    ///
    /// Control, unknown and user-defined tokens give their text, with BOS and
    /// EOS among them, and unused tokens give nothing. This is what
    /// `llama_detokenize` gives with `unparse_special` and without
    /// `remove_special`, before it removes any space (`docs/tokenizer.md`).
    pub fn decode(&self, ids: &[u32]) -> Result<Vec<u8>, UnknownToken> {
        let mut bytes = Vec::new();
        for (position, &id) in ids.iter().enumerate() {
            let tokens = &self.vocab().tokens;
            let token = tokens.get(id as usize).ok_or(UnknownToken {
                position,
                id,
                n_tokens: tokens.len(),
            })?;
            match self {
                Tokenizer::Bpe(_) => bpe::decode(token, &mut bytes),
            }
        }
        Ok(bytes)
    }
}
