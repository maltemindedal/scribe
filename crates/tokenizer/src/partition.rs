//! Cuts a text at special tokens, as `tokenizer_st_partition` in llama.cpp's
//! `src/llama-vocab.cpp` does.

use crate::{Attributes, Vocab};

/// A piece of a text after [`Vocab::partition`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fragment<'t> {
    /// Ordinary text, never empty.
    Text(&'t str),
    /// The id of a special token.
    Token(u32),
}

impl Vocab {
    /// Cuts `text` at the special tokens in it. The fragments are in order and
    /// cover the whole text.
    ///
    /// Control and unknown tokens are found only when `parse_special` is true.
    /// User-defined tokens, such as Qwen3's `<think>`, are found either way.
    ///
    /// The longest token is cut out first, everywhere in the text, then the
    /// next one from what is left. So a long token wins over a shorter one
    /// that starts before it. Between tokens of one length the lower id goes
    /// first; llama.cpp leaves that order to an unstable sort.
    pub fn partition<'t>(&self, text: &'t str, parse_special: bool) -> Vec<Fragment<'t>> {
        let mut fragments = Vec::new();
        if !text.is_empty() {
            fragments.push(Fragment::Text(text));
        }
        for &id in &self.special {
            let token = &self.tokens[id as usize];
            let asked_for = Attributes::CONTROL | Attributes::UNKNOWN;
            if !parse_special && token.attributes.intersects(asked_for) {
                continue;
            }
            // Most special tokens are not in most texts.
            if !text.contains(&*token.text) {
                continue;
            }
            let mut cut = Vec::new();
            for fragment in fragments {
                let Fragment::Text(piece) = fragment else {
                    cut.push(fragment);
                    continue;
                };
                for (i, part) in piece.split(&*token.text).enumerate() {
                    if i > 0 {
                        cut.push(Fragment::Token(id));
                    }
                    if !part.is_empty() {
                        cut.push(Fragment::Text(part));
                    }
                }
            }
            fragments = cut;
        }
        fragments
    }
}
