//! The tokens of a model and what the loader knows about each.

use std::cmp::Reverse;
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::ops::BitOr;
use std::sync::Arc;

use gguf::Gguf;

use crate::{Error, metadata, special};

/// What kind of token this is, llama.cpp's `llama_token_attr`.
///
/// A set, because the loader adds [`CONTROL`](Self::CONTROL) and
/// [`UNUSED`](Self::UNUSED) to the type from the file. Qwen3's `</s>` is
/// `NORMAL | CONTROL`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Attributes(u8);

impl Attributes {
    /// The empty set, for a token type that llama.cpp does not know.
    pub const UNDEFINED: Self = Self(0);
    pub const UNKNOWN: Self = Self(1);
    pub const UNUSED: Self = Self(1 << 1);
    pub const NORMAL: Self = Self(1 << 2);
    pub const CONTROL: Self = Self(1 << 3);
    pub const USER_DEFINED: Self = Self(1 << 4);
    pub const BYTE: Self = Self(1 << 5);

    /// Whether the two sets share an attribute.
    pub fn intersects(self, other: Self) -> bool {
        self.0 & other.0 != 0
    }

    /// From an element of `tokenizer.ggml.token_type`.
    fn from_token_type(id: i32) -> Self {
        match id {
            1 => Self::NORMAL,
            2 => Self::UNKNOWN,
            3 => Self::CONTROL,
            4 => Self::USER_DEFINED,
            5 => Self::UNUSED,
            6 => Self::BYTE,
            _ => Self::UNDEFINED,
        }
    }
}

impl BitOr for Attributes {
    type Output = Self;

    fn bitor(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Token {
    pub(crate) text: Arc<str>,
    pub(crate) attributes: Attributes,
    score: f32,
}

/// The tokens of a model, its special tokens, and which tokens end or must
/// not appear in a generation.
///
/// Ids run from 0 to [`len`](Self::len). Every id that a method returns is in
/// that range.
#[derive(Clone, Debug)]
pub struct Vocab {
    pub(crate) tokens: Vec<Token>,
    pub(crate) ids: HashMap<Arc<str>, u32>,
    /// The tokens that [`partition`](Self::partition) looks for, in its order.
    pub(crate) special: Vec<u32>,
    bos: Option<u32>,
    eos: Option<u32>,
    eot: Option<u32>,
    pad: Option<u32>,
    add_bos: bool,
    add_eos: bool,
    end_of_generation: Vec<u32>,
    never_sample: Vec<u32>,
}

impl Vocab {
    /// `add_bos` is the value for a file without `add_bos_token`.
    pub(crate) fn load(gguf: &Gguf<'_>, add_bos: bool) -> Result<Self, Error> {
        special::reject_whitespace_stripping(gguf)?;
        let (mut tokens, ids) = load_tokens(gguf)?;

        let id = |key| special::token_id(gguf, key, tokens.len());
        const BOS: &str = "tokenizer.ggml.bos_token_id";
        const EOS: &str = "tokenizer.ggml.eos_token_id";
        let (bos, eos) = (id(BOS)?, id(EOS)?);
        let pad = id("tokenizer.ggml.padding_token_id")?;

        let add_bos = metadata::boolean(gguf, "tokenizer.ggml.add_bos_token")?.unwrap_or(add_bos);
        let add_eos = metadata::boolean(gguf, "tokenizer.ggml.add_eos_token")?.unwrap_or(false);
        for (add, id, key) in [(add_bos, bos, BOS), (add_eos, eos, EOS)] {
            if add && id.is_none() {
                return Err(Error::MissingKey(key));
            }
        }

        let (eot, ends) = special::resolve(gguf, eos, &mut tokens, &ids)?;

        let with = |attributes| {
            (0u32..)
                .zip(&tokens)
                .filter(move |(_, t)| t.attributes.intersects(attributes))
        };
        let never_sample = with(Attributes::UNUSED)
            .map(|(id, _)| id)
            .filter(|id| !ends.contains(id))
            .collect();
        let mut special: Vec<(u32, &Token)> =
            with(Attributes::CONTROL | Attributes::USER_DEFINED | Attributes::UNKNOWN).collect();
        // Stable, so tokens of one length stay in the order of their ids.
        special.sort_by_key(|(_, token)| Reverse(token.text.len()));
        let special = special.into_iter().map(|(id, _)| id).collect();

        Ok(Vocab {
            tokens,
            ids,
            special,
            bos,
            eos,
            eot,
            pad,
            add_bos,
            add_eos,
            end_of_generation: ends.into_iter().collect(),
            never_sample,
        })
    }

    /// The number of tokens, including padding rows such as `[PAD151669]`.
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// The text of a token as the file has it. Byte-level BPE stores a normal
    /// token in the GPT-2 byte alphabet, where a space is `Ġ`.
    pub fn text(&self, id: u32) -> Option<&str> {
        self.tokens.get(id as usize).map(|t| &*t.text)
    }

    /// The token with exactly this [`text`](Self::text).
    pub fn id(&self, text: &str) -> Option<u32> {
        self.ids.get(text).copied()
    }

    pub fn attributes(&self, id: u32) -> Option<Attributes> {
        self.tokens.get(id as usize).map(|t| t.attributes)
    }

    /// The token's score, 0 when the file has no scores. BPE does not use it.
    pub fn score(&self, id: u32) -> Option<f32> {
        self.tokens.get(id as usize).map(|t| t.score)
    }

    /// The file's BOS token. Whether a text gets it is [`add_bos`](Self::add_bos).
    pub fn bos(&self) -> Option<u32> {
        self.bos
    }

    pub fn eos(&self) -> Option<u32> {
        self.eos
    }

    /// The end-of-turn token, from the file or found by its text.
    pub fn eot(&self) -> Option<u32> {
        self.eot
    }

    pub fn pad(&self) -> Option<u32> {
        self.pad
    }

    /// Whether a text starts with [`bos`](Self::bos) when special tokens are
    /// added. [`bos`](Self::bos) is then never `None`.
    pub fn add_bos(&self) -> bool {
        self.add_bos
    }

    /// The same for [`eos`](Self::eos) at the end of a text.
    pub fn add_eos(&self) -> bool {
        self.add_eos
    }

    /// The tokens that end a generation, in ascending order. Stop at these, not
    /// at [`eos`](Self::eos) and [`eot`](Self::eot): there are usually more, and
    /// gpt-oss has an end-of-turn token that ends only a message.
    pub fn end_of_generation(&self) -> &[u32] {
        &self.end_of_generation
    }

    pub fn is_end_of_generation(&self, id: u32) -> bool {
        self.end_of_generation.binary_search(&id).is_ok()
    }

    /// The unused tokens, such as Qwen3's `[PAD…]` rows, in ascending order.
    /// `sampler::Sampler::new` takes this list. llama.cpp has no such rule.
    pub fn never_sample(&self) -> &[u32] {
        &self.never_sample
    }
}

type Tokens = (Vec<Token>, HashMap<Arc<str>, u32>);

fn load_tokens(gguf: &Gguf<'_>) -> Result<Tokens, Error> {
    let mut tokens = Vec::new();
    let mut ids = HashMap::new();
    for (id, text) in (0u32..).zip(metadata::strings(gguf, "tokenizer.ggml.tokens")?) {
        if text.contains('\0') {
            return Err(Error::NulInToken { id });
        }
        let text: Arc<str> = if text.is_empty() {
            format!("[EMPTY_{id}]").into()
        } else {
            text.into()
        };
        match ids.entry(Arc::clone(&text)) {
            Entry::Vacant(entry) => entry.insert(id),
            Entry::Occupied(entry) => {
                return Err(Error::DuplicateToken {
                    text: text.to_string(),
                    first: *entry.get(),
                    second: id,
                });
            }
        };
        tokens.push(Token {
            text,
            attributes: Attributes::NORMAL,
            score: 0.0,
        });
    }

    let types = metadata::per_token(
        gguf,
        "tokenizer.ggml.token_type",
        "an array of i32",
        tokens.len(),
        |array| Some(array.i32s()?.map(Attributes::from_token_type).collect()),
    )?;
    for (token, attributes) in tokens.iter_mut().zip(types.into_iter().flatten()) {
        token.attributes = attributes;
    }
    let scores = metadata::per_token(
        gguf,
        "tokenizer.ggml.scores",
        "an array of f32 or i32",
        tokens.len(),
        |array| match array.f32s() {
            Some(scores) => Some(scores.collect()),
            None => Some(array.i32s()?.map(|score| score as f32).collect()),
        },
    )?;
    for (token, score) in tokens.iter_mut().zip(scores.into_iter().flatten()) {
        token.score = score;
    }
    Ok((tokens, ids))
}
