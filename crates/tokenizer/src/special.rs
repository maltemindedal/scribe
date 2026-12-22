//! Which tokens are special, by the rules of `llama_vocab::impl::load` in
//! llama.cpp's `src/llama-vocab.cpp`, lines 2712 to 3159.
//!
//! GGUF files often mark these tokens wrongly, so llama.cpp also goes by their
//! text. The lists are copied from there.

use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use gguf::Gguf;

use crate::vocab::Token;
use crate::{Attributes, Error, metadata};

/// A token that is found by an id in the file, or else by its text.
struct Role {
    /// The second is a deprecated name. Either ends the search by text.
    keys: &'static [&'static str],
    /// The first text that is a token wins. llama.cpp takes the first in the
    /// order of a hash map.
    texts: &'static [&'static str],
    ends_generation: bool,
}

const EOT: Role = Role {
    keys: &["tokenizer.ggml.eot_token_id"],
    texts: &[
        "<|eot_id|>",
        "<|im_end|>",
        "<|end|>",
        "<end_of_turn>",
        "<|endoftext|>",
        "<|end_of_text|>",
        "<EOT>",
        "_<EOT>",
        "[EOT]",
        "<｜end▁of▁sentence｜>",
        "<end_of_utterance>",
    ],
    ends_generation: true,
};

const OTHER_ROLES: &[Role] = &[
    Role {
        keys: &["tokenizer.ggml.eom_token_id"],
        texts: &["<|eom_id|>"],
        ends_generation: true,
    },
    Role {
        keys: &[
            "tokenizer.ggml.fim_pre_token_id",
            "tokenizer.ggml.prefix_token_id",
        ],
        texts: &[
            "<|fim_prefix|>",
            "<fim-prefix>",
            "<fim_prefix>",
            "<｜fim▁begin｜>",
            "<PRE>",
            "▁<PRE>",
            "<|code_prefix|>",
            "<|prefix|>",
            "<|plamo:fim_prefix|>",
        ],
        ends_generation: false,
    },
    Role {
        keys: &[
            "tokenizer.ggml.fim_suf_token_id",
            "tokenizer.ggml.suffix_token_id",
        ],
        texts: &[
            "<|fim_suffix|>",
            "<fim-suffix>",
            "<fim_suffix>",
            "<｜fim▁hole｜>",
            "<SUF>",
            "▁<SUF>",
            "<|code_suffix|>",
            "<|suffix|>",
            "<|plamo:fim_suffix|>",
        ],
        ends_generation: false,
    },
    Role {
        keys: &[
            "tokenizer.ggml.fim_mid_token_id",
            "tokenizer.ggml.middle_token_id",
        ],
        texts: &[
            "<|fim_middle|>",
            "<fim-middle>",
            "<fim_middle>",
            "<｜fim▁end｜>",
            "<MID>",
            "▁<MID>",
            "<|code_middle|>",
            "<|middle|>",
            "<|plamo:fim_middle|>",
        ],
        ends_generation: false,
    },
    Role {
        keys: &["tokenizer.ggml.fim_pad_token_id"],
        texts: &["<|fim_pad|>", "<fim-pad>", "<fim_pad>", "<PAD>", "[PAD]"],
        ends_generation: true,
    },
    Role {
        keys: &["tokenizer.ggml.fim_rep_token_id"],
        texts: &[
            "<|fim_repo|>",
            "<|repo_name|>",
            "<fim-repo>",
            "<REPO>",
            "<reponame>",
        ],
        ends_generation: true,
    },
    Role {
        keys: &["tokenizer.ggml.fim_sep_token_id"],
        texts: &["<|file_sep|>", "<|plamo:file_separator|>"],
        ends_generation: true,
    },
];

/// Every token with one of these texts ends a generation.
const END_OF_GENERATION: &[&str] = &[
    "<|eot_id|>",
    "<|im_end|>",
    "<|end|>",
    "<|return|>",
    "<|call|>",
    "<|flush|>",
    "<|calls|>",
    "<end_of_turn>",
    "<|endoftext|>",
    "</s>",
    "<|eom_id|>",
    "<EOT>",
    "_<EOT>",
    "[EOT]",
    "[EOS]",
    "<|end_of_text|>",
    "<end_of_utterance>",
    "<eos>",
    "<turn|>",
    "<|tool_response>",
    "<｜end▁of▁sentence｜>",
    "[e~[",
    "<|ifm|im_end|>",
];

/// gpt-oss: these are part of the output.
const ALWAYS_USER_DEFINED: &[&str] = &["<|channel|>", "<|message|>", "<|start|>", "<|constrain|>"];

/// Models whose special tokens take the whitespace beside them, by a part of
/// the value in any case (lines 3195 to 3262). For some, llama.cpp does so only
/// if the vocabulary has a mask token or the architecture is in lower case;
/// Scribe goes by the name alone. llama.cpp also has four values of
/// `tokenizer.ggml.pre` here, which Scribe refuses anyway.
const STRIPS_WHITESPACE: &[(&str, &[&str])] = &[
    ("general.name", &["phi-3", "phi3", "modern-bert"]),
    ("general.architecture", &["nomic-bert-moe", "jina-bert-v3"]),
];

pub(crate) fn reject_whitespace_stripping(gguf: &Gguf<'_>) -> Result<(), Error> {
    for &(key, parts) in STRIPS_WHITESPACE {
        let value = metadata::string(gguf, key)?.unwrap_or_default();
        let lower = value.to_ascii_lowercase();
        if parts.iter().any(|part| lower.contains(part)) {
            return Err(Error::StripsWhitespace {
                key,
                value: value.to_owned(),
            });
        }
    }
    Ok(())
}

/// An id in the file, which must be a token.
pub(crate) fn token_id(
    gguf: &Gguf<'_>,
    key: &'static str,
    n_tokens: usize,
) -> Result<Option<u32>, Error> {
    match metadata::token_id(gguf, key)? {
        Some(id) if id as usize >= n_tokens => Err(Error::TokenOutOfRange { key, id, n_tokens }),
        id => Ok(id),
    }
}

/// Finds the EOT token and the tokens that end a generation, and corrects the
/// attributes. The steps are in llama.cpp's order, because later ones read
/// what earlier ones wrote.
pub(crate) fn resolve(
    gguf: &Gguf<'_>,
    eos: Option<u32>,
    tokens: &mut [Token],
    ids: &HashMap<Arc<str>, u32>,
) -> Result<(Option<u32>, BTreeSet<u32>), Error> {
    let id_of = |text: &str| ids.get(text).copied();
    let mut ends: BTreeSet<u32> = eos.into_iter().collect();

    let mut find = |role: &Role| -> Result<Option<u32>, Error> {
        let mut found = None;
        for key in role.keys {
            found = token_id(gguf, key, tokens.len())?.or(found);
        }
        if found.is_none() {
            found = role.texts.iter().find_map(|text| id_of(text));
            if let Some(id) = found {
                add(tokens, id, Attributes::CONTROL);
            }
        }
        if role.ends_generation {
            ends.extend(found);
        }
        Ok(found)
    };
    let eot = find(&EOT)?;
    for role in OTHER_ROLES {
        find(role)?;
    }

    for token in tokens.iter_mut() {
        if token.attributes.intersects(Attributes::CONTROL) && token.text.contains("unused") {
            token.attributes = token.attributes | Attributes::UNUSED;
        }
    }

    for id in END_OF_GENERATION.iter().filter_map(|text| id_of(text)) {
        ends.insert(id);
        add(tokens, id, Attributes::CONTROL);
    }

    for id in ALWAYS_USER_DEFINED.iter().filter_map(|text| id_of(text)) {
        tokens[id as usize].attributes = Attributes::USER_DEFINED;
    }

    let ending = |ends: &BTreeSet<u32>, text| id_of(text).filter(|id| ends.contains(id));
    let has = |ends: &BTreeSet<u32>, text| ending(ends, text).is_some();

    // gpt-oss and solar-open: `<|end|>` ends a message, not the generation.
    if let Some(end) = ending(&ends, "<|end|>")
        && (has(&ends, "<|call|>") || has(&ends, "<|calls|>"))
        && (has(&ends, "<|return|>") || has(&ends, "<|flush|>"))
    {
        ends.remove(&end);
        tokens[end as usize].attributes = Attributes::USER_DEFINED;
    }
    // Gemma 4 and PLaMo: `</s>` is an ordinary text.
    if let Some(s) = ending(&ends, "</s>")
        && (has(&ends, "<|tool_response>") || has(&ends, "<|plamo:eos|>"))
    {
        ends.remove(&s);
        tokens[s as usize].attributes = Attributes::NORMAL;
    }
    Ok((eot, ends))
}

fn add(tokens: &mut [Token], id: u32, attributes: Attributes) {
    let token = &mut tokens[id as usize];
    token.attributes = token.attributes | attributes;
}
