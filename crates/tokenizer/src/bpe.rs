//! What byte-level BPE adds to the vocabulary: which pre-tokenizer splits the
//! text, the merges, and how a piece of text becomes tokens.

use std::cell::RefCell;
use std::collections::HashMap;

use gguf::Gguf;

use crate::merge::Scratch;
use crate::vocab::Token;
use crate::{Attributes, Error, Vocab, alphabet, metadata, pre_tokenize};

thread_local! {
    /// Shared by all tokenizers of the thread, and empty between two calls.
    static SCRATCH: RefCell<Scratch> = RefCell::default();
}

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
    /// The token of each byte. Some vocabularies lack a few.
    bytes: [Option<u32>; 256],
}

impl Bpe {
    pub(crate) fn load(gguf: &Gguf<'_>) -> Result<Self, Error> {
        const PRE: &str = "tokenizer.ggml.pre";
        let name = metadata::string(gguf, PRE)?.ok_or(Error::MissingKey(PRE))?;
        let pre_tokenizer = PreTokenizer::from_name(name)
            .ok_or_else(|| Error::UnsupportedPreTokenizer(name.to_owned()))?;
        let vocab = Vocab::load(gguf, pre_tokenizer.adds_bos())?;
        let merges = load_merges(gguf, &vocab)?;
        let mut byte = 0..=u8::MAX;
        let bytes = std::array::from_fn(|_| {
            let mut text = [0; 4];
            vocab.id(alphabet::character(byte.next()?).encode_utf8(&mut text))
        });
        Ok(Bpe {
            bytes,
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

    /// Appends the tokens of a text without special tokens.
    pub(crate) fn encode(&self, text: &str, out: &mut Vec<u32>) {
        SCRATCH.with_borrow_mut(|scratch| {
            for word in pre_tokenize(self.pre_tokenizer, text) {
                self.encode_word(word, scratch, out);
            }
            scratch.release();
        });
    }

    fn encode_word(&self, word: &str, scratch: &mut Scratch, out: &mut Vec<u32>) {
        if self.pre_tokenizer.ignore_merges() {
            let word: String = word.bytes().map(alphabet::character).collect();
            if let Some(id) = self.vocab.id(&word) {
                out.push(id);
                return;
            }
        }
        // A byte without a token is left out, as in llama.cpp. No merge has it,
        // so the bytes on its two sides never meet.
        let token = |&byte: &u8| self.bytes[usize::from(byte)];
        for run in word.as_bytes().split(|byte| token(byte).is_none()) {
            let ids = run.iter().filter_map(token);
            scratch.merge(ids, |left, right| self.merge(left, right), out);
        }
    }
}

/// Appends the bytes of one token, `token_to_piece` in llama.cpp.
pub(crate) fn decode(token: &Token, out: &mut Vec<u8>) {
    let is = |attributes| token.attributes.intersects(attributes);
    if is(Attributes::UNKNOWN | Attributes::CONTROL | Attributes::USER_DEFINED) {
        out.extend_from_slice(token.text.as_bytes());
    } else if is(Attributes::NORMAL) {
        for c in token.text.chars() {
            match alphabet::byte(c) {
                Some(byte) => out.push(byte),
                // llama.cpp writes `[UNK_BYTE_0x…]` with the whole text in it,
                // once for each such character.
                None => out.extend_from_slice(c.encode_utf8(&mut [0; 4]).as_bytes()),
            }
        }
    } else if is(Attributes::BYTE) {
        let hex = token.text.strip_prefix("<0x");
        let hex = hex.and_then(|hex| hex.strip_suffix('>'));
        // `from_str_radix` takes a sign and any number of digits.
        let hex = hex.filter(|hex| hex.len() == 2 && !hex.starts_with('+'));
        out.extend(hex.and_then(|hex| u8::from_str_radix(hex, 16).ok()));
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::support::Header;

    /// Each test has its own thread, and so its own buffers.
    #[test]
    fn calls_share_buffers_that_a_long_word_does_not_leave_large() {
        let buffers = || SCRATCH.with_borrow(Scratch::buffers);
        let t = Header::bytes("qwen2", &["a a"], &[]).load().unwrap();
        let tokens = |text: &str| t.encode(text, false, false).len();

        assert_eq!(tokens(&"a".repeat(1000)), 500);
        let first = buffers();
        assert!(first.1 >= 1000 && first.2 >= 999, "{first:?}");
        assert_eq!(tokens("aa a aa"), 5);
        assert_eq!(buffers(), first);

        assert_eq!(tokens(&"a".repeat(1 << 20)), 1 << 19);
        let (_, symbols, queue) = buffers();
        assert!(symbols <= 4096 && queue <= 4096, "{symbols}, {queue}");
    }
}
