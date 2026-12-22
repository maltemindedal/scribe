//! What byte-level BPE adds to the vocabulary: which pre-tokenizer splits the
//! text, and the merges.

use std::collections::HashMap;

use gguf::Gguf;

use crate::{Error, Vocab, metadata};

/// Which rules split a text into words before the merges.
///
/// `tokenizer.ggml.pre` selects one. llama.cpp knows many more names, and
/// takes a file without the key as `default`. Scribe refuses both.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreTokenizer {
    /// `qwen2`
    Qwen2,
    /// `qwen35`
    Qwen35,
    /// `llama-bpe`, `llama3` and `lfm2`
    Llama3,
    /// `smollm`
    Smollm,
    /// `gpt-2`
    Gpt2,
}

impl PreTokenizer {
    fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "qwen2" => PreTokenizer::Qwen2,
            "qwen35" => PreTokenizer::Qwen35,
            "llama-bpe" | "llama3" | "lfm2" => PreTokenizer::Llama3,
            "smollm" => PreTokenizer::Smollm,
            "gpt-2" => PreTokenizer::Gpt2,
            _ => return None,
        })
    }

    /// Whether a word that is a token as a whole becomes that token, without
    /// any merge.
    pub fn ignore_merges(self) -> bool {
        self == PreTokenizer::Llama3
    }

    /// `add_bos_token` for a file without that key.
    fn adds_bos(self) -> bool {
        self == PreTokenizer::Llama3
    }
}

/// One entry of the merge table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Merge {
    /// The lowest rank merges first.
    pub rank: u32,
    /// The token that the two become.
    pub id: u32,
}

/// The data of a byte-level BPE tokenizer.
#[derive(Clone, Debug)]
pub struct Bpe {
    vocab: Vocab,
    pre_tokenizer: PreTokenizer,
    merges: HashMap<(u32, u32), Merge>,
}

impl Bpe {
    pub(crate) fn load(gguf: &Gguf<'_>) -> Result<Self, Error> {
        const PRE: &str = "tokenizer.ggml.pre";
        let name = metadata::string(gguf, PRE)?.ok_or(Error::MissingKey(PRE))?;
        let pre_tokenizer = PreTokenizer::from_name(name)
            .ok_or_else(|| Error::UnsupportedPreTokenizer(name.to_owned()))?;
        let vocab = Vocab::load(gguf, pre_tokenizer.adds_bos())?;
        let merges = load_merges(gguf, &vocab)?;
        Ok(Bpe {
            vocab,
            pre_tokenizer,
            merges,
        })
    }

    pub fn vocab(&self) -> &Vocab {
        &self.vocab
    }

    pub fn pre_tokenizer(&self) -> PreTokenizer {
        self.pre_tokenizer
    }

    /// What two adjacent tokens merge into, if they do.
    pub fn merge(&self, left: u32, right: u32) -> Option<Merge> {
        self.merges.get(&(left, right)).copied()
    }
}

fn load_merges(gguf: &Gguf<'_>, vocab: &Vocab) -> Result<HashMap<(u32, u32), Merge>, Error> {
    let mut merges = HashMap::new();
    let mut joined = String::new();
    for (rank, text) in (0u32..).zip(metadata::strings(gguf, "tokenizer.ggml.merges")?) {
        let index = rank as usize;
        let (left, right) = text
            .split_once(' ')
            .filter(|(l, r)| !l.is_empty() && !r.is_empty() && !r.contains(' '))
            .ok_or_else(|| Error::MalformedMerge {
                index,
                text: text.to_owned(),
            })?;
        let find = |part: &str| {
            vocab.id(part).ok_or_else(|| Error::UnknownMergeToken {
                index,
                text: part.to_owned(),
            })
        };
        joined.clear();
        joined.push_str(left);
        joined.push_str(right);
        let id = find(&joined);
        let pair = (find(left)?, find(right)?);
        // A repeated pair keeps its first rank, as in llama.cpp.
        merges.entry(pair).or_insert(Merge { rank, id: id? });
    }
    Ok(merges)
}
