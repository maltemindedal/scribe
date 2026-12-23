//! The pre-tokenizers against a regular expression engine, which reads the same
//! rules from the models' expressions.
//!
//! Scribe follows llama.cpp, so where the two disagree, the engine is wrong.
//! Nothing is left out for that reason: the sweep requires the code points on
//! which they disagree to be exactly the ones that are listed here.

#![allow(
    clippy::unwrap_used,
    clippy::panic,
    reason = "test code: a failed unwrap is the test failing"
)]

mod support;

use std::path::PathBuf;

use fancy_regex::Regex;
use tokenizer::PreTokenizer::{self, Gpt2, Llama3, Qwen2, Qwen35, Smollm};
use tokenizer::pre_tokenize;

// Copied from `llm_tokenizer_bpe` in llama.cpp's src/llama-vocab.cpp, at the
// commit in tools/llama.cpp/PIN.
const QWEN2: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const QWEN35: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const LLAMA3: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const DIGIT: &str = r"\p{N}";
const GPT2: &str = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)";

// The comments beside the first three quote "the original regex from
// tokenizer.json", which folds the contractions by Unicode's rules.
const QWEN2_ORIGINAL: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const QWEN35_ORIGINAL: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const LLAMA3_ORIGINAL: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

struct Oracle {
    variant: PreTokenizer,
    /// Each splits the parts that the one before it made.
    steps: Vec<Regex>,
    /// It folds U+017F, the long s, to `s`, which llama.cpp does not.
    folds_long_s: bool,
}

impl Oracle {
    fn new(variant: PreTokenizer, expressions: &[&str]) -> Self {
        Oracle {
            variant,
            steps: expressions.iter().map(|e| Regex::new(e).unwrap()).collect(),
            folds_long_s: expressions[0].starts_with("(?i:"),
        }
    }

    /// The ends of the pieces. What no alternative matches is a piece too, as in
    /// llama.cpp's `unicode_regex_split_stl`.
    fn ends(&self, text: &str) -> Vec<usize> {
        let mut ends = vec![text.len()];
        for step in &self.steps {
            let mut finer = Vec::new();
            let mut start = 0;
            for end in ends {
                let part = &text[start..end];
                let mut at = 0;
                for found in step.find_iter(part) {
                    let found = found.unwrap();
                    if found.start() > at {
                        finer.push(start + found.start());
                    }
                    finer.push(start + found.end());
                    at = found.end();
                }
                if at < part.len() {
                    finer.push(end);
                }
                start = end;
            }
            ends = finer;
        }
        ends
    }

    fn agrees(&self, text: &str) -> bool {
        let mut at = 0;
        let ours = pre_tokenize(self.variant, text).map(|piece| {
            at += piece.len();
            at
        });
        ours.eq(self.ends(text))
    }

    #[track_caller]
    fn check(&self, text: &str) {
        if self.agrees(text) {
            return;
        }
        // From the first difference on, a few pieces of each.
        let ours: Vec<&str> = pre_tokenize(self.variant, text).collect();
        let mut start = 0;
        let theirs = self.ends(text).into_iter().map(|end| {
            let piece = &text[start..end];
            start = end;
            piece
        });
        let theirs: Vec<&str> = theirs.collect();
        let same = ours.iter().zip(&theirs).take_while(|(a, b)| a == b).count();
        panic!(
            "{:?} on {text:.200?}, piece {same}\n  ours: {:?}\noracle: {:?}",
            self.variant,
            ours.iter().skip(same).take(5).collect::<Vec<_>>(),
            theirs.iter().skip(same).take(5).collect::<Vec<_>>()
        );
    }
}

fn oracles() -> Vec<Oracle> {
    vec![
        Oracle::new(Qwen2, &[QWEN2]),
        Oracle::new(Qwen35, &[QWEN35]),
        Oracle::new(Llama3, &[LLAMA3]),
        Oracle::new(Smollm, &[DIGIT, GPT2]),
        Oracle::new(Gpt2, &[GPT2]),
        Oracle::new(Qwen2, &[QWEN2_ORIGINAL]),
        Oracle::new(Qwen35, &[QWEN35_ORIGINAL]),
        Oracle::new(Llama3, &[LLAMA3_ORIGINAL]),
    ]
}

fn repo_root() -> PathBuf {
    std::env::var_os("CARGO_MANIFEST_DIR")
        .map_or_else(|| env!("CARGO_MANIFEST_DIR").into(), PathBuf::from)
        .join("../..")
}

#[test]
fn every_text_of_the_corpus_splits_like_the_expressions() {
    let path = repo_root().join("tests/golden/tokenizer/corpus.jsonl");
    let corpus = std::fs::read_to_string(path).unwrap();
    let texts: Vec<String> = corpus
        .lines()
        .map(|line| {
            let (_, text) = line.split_once(r#", "text": ""#).unwrap();
            let (text, rest) = support::json_string(text);
            assert_eq!(rest, "}", "{line}");
            text
        })
        .collect();
    assert!(texts.len() >= 936, "{}", texts.len());
    let oracles = oracles();
    for text in &texts {
        oracles.iter().for_each(|oracle| oracle.check(text));
    }

    // Once more as one text, where each line has another line after it. The
    // engine gives a letter of NEWER another word than Scribe before a line
    // break, so the lines with NEWER are left out here, and only those.
    let is_newer = |c: char| {
        let of = |(_, first, last): &(char, u32, u32)| (*first..=*last).contains(&u32::from(c));
        NEWER.iter().any(of)
    };
    let (newer, joined): (Vec<&str>, Vec<&str>) = texts
        .iter()
        .map(String::as_str)
        .partition(|text| text.contains(is_newer));
    assert_eq!(newer, NEWER_IN_CORPUS);
    let joined = joined.join("\n");
    oracles.iter().for_each(|oracle| oracle.check(&joined));
}

/// The texts of the corpus with a code point of NEWER.
const NEWER_IN_CORPUS: &[&str] = &[
    "\u{1c89}",
    "\u{1c8a}",
    "\u{10d40}",
    "\u{1c89}\u{1c8a} mixed with assigned letters",
];

/// What a rule can tell apart: each class, and each character that a rule names.
const ALPHABET: &str = "asL' \t\n\r1!\u{301}\u{2028}日\u{378}";

#[test]
fn every_short_text_splits_like_the_expressions() {
    for oracle in oracles() {
        let mut texts = vec![String::new()];
        for _ in 0..4 {
            texts = texts
                .iter()
                .flat_map(|text| ALPHABET.chars().map(move |c| format!("{text}{c}")))
                .collect();
            texts.iter().for_each(|text| oracle.check(text));
        }
    }
}

#[test]
fn random_texts_split_like_the_expressions() {
    let more = "StreEvlmd  \n٣½\u{b}\u{85}\u{a0}\u{3000}\0\u{200d}é😀\u{93f}\u{e000}\u{10ffff}";
    let chars: Vec<char> = ALPHABET.chars().chain(more.chars()).collect();
    // SplitMix64.
    let mut state = 15u64;
    let mut random = move |below: usize| {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) % below as u64) as usize
    };
    let oracles = oracles();
    for _ in 0..3000 {
        let mut text = String::new();
        for _ in 0..random(40) {
            // Runs, because most rules take one.
            let c = chars[random(chars.len())];
            (0..=random(4)).for_each(|_| text.push(c));
        }
        oracles.iter().for_each(|oracle| oracle.check(&text));
    }
}

/// The letters, numbers and marks that Unicode 16.0 added, with their class.
///
/// `regex-syntax`, the engine's table, is of 16.0. llama.cpp's is of 15.1, where
/// these are unassigned, so to Scribe they are plain other characters. A new
/// `regex-syntax` or a new `tools/llama.cpp/PIN` changes this list.
const NEWER: &[(char, u32, u32)] = &[
    ('M', 0x897, 0x897),
    ('L', 0x1c89, 0x1c8a),
    ('L', 0xa7cb, 0xa7cd),
    ('L', 0xa7da, 0xa7dc),
    ('L', 0x105c0, 0x105f3),
    ('N', 0x10d40, 0x10d49),
    ('L', 0x10d4a, 0x10d65),
    ('M', 0x10d69, 0x10d6d),
    ('L', 0x10d6f, 0x10d85),
    ('L', 0x10ec2, 0x10ec4),
    ('M', 0x10efc, 0x10efc),
    ('L', 0x11380, 0x11389),
    ('L', 0x1138b, 0x1138b),
    ('L', 0x1138e, 0x1138e),
    ('L', 0x11390, 0x113b5),
    ('L', 0x113b7, 0x113b7),
    ('M', 0x113b8, 0x113c0),
    ('M', 0x113c2, 0x113c2),
    ('M', 0x113c5, 0x113c5),
    ('M', 0x113c7, 0x113ca),
    ('M', 0x113cc, 0x113d0),
    ('L', 0x113d1, 0x113d1),
    ('M', 0x113d2, 0x113d2),
    ('L', 0x113d3, 0x113d3),
    ('M', 0x113e1, 0x113e2),
    ('N', 0x116d0, 0x116e3),
    ('L', 0x11bc0, 0x11be0),
    ('N', 0x11bf0, 0x11bf9),
    ('M', 0x11f5a, 0x11f5a),
    ('L', 0x13460, 0x143fa),
    ('L', 0x16100, 0x1611d),
    ('M', 0x1611e, 0x1612f),
    ('N', 0x16130, 0x16139),
    ('L', 0x16d40, 0x16d6c),
    ('N', 0x16d70, 0x16d79),
    ('L', 0x18cff, 0x18cff),
    ('N', 0x1ccf0, 0x1ccf9),
    ('L', 0x1e5d0, 0x1e5ed),
    ('M', 0x1e5ee, 0x1e5ef),
    ('L', 0x1e5f0, 0x1e5f0),
    ('N', 0x1e5f1, 0x1e5fa),
];

/// Where a code point stands in the sweep, beside standing alone: in the text
/// of the committed sweep, next to a letter, a digit, whitespace, a line break
/// and punctuation, on both sides, and four times in a row.
const CONTEXTS: &[&str] = &[
    "x{}y  {}'s",
    "1{}1\t{} ",
    "\n{}\n",
    "!{}! {}{}{}{}",
    "'{}e'l{}",
];

const CONTEXTS_OF_CONTRACTIONS: &[&str] = &["'{}e'l{}", "{}'{}l's{}"];

/// The code points of planes 0 to 3 on which an oracle and Scribe disagree,
/// alone or in any context.
fn disagreements(oracle: &Oracle, contexts: &[&str]) -> Vec<char> {
    let mut found = Vec::new();
    for block in (0..0x40000).step_by(256) {
        // The surrogates are no `char`.
        let chars: Vec<char> = (block..block + 256).filter_map(char::from_u32).collect();
        let mut differ: Vec<char> = chars
            .iter()
            .copied()
            .filter(|c| !oracle.agrees(c.encode_utf8(&mut [0; 4])))
            .collect();
        for context in contexts {
            // One text for the block, because a call costs more than a character.
            // The ends keep a code point from joining the next one.
            let place = |c: &char| {
                let parts: Vec<&str> = context.split("{}").collect();
                format!("\t \n{}\t \n", parts.join(&c.to_string()))
            };
            if !oracle.agrees(&chars.iter().map(place).collect::<String>()) {
                let before = differ.len();
                differ.extend(chars.iter().filter(|c| !oracle.agrees(&place(c))));
                assert!(
                    differ.len() > before,
                    "{:?}, block {block:X}: differs only as a whole in {context:?}",
                    oracle.variant
                );
            }
        }
        differ.sort_unstable();
        differ.dedup();
        found.extend(differ);
    }
    found
}

fn ranges(chars: &[char]) -> Vec<(u32, u32)> {
    let mut out: Vec<(u32, u32)> = Vec::new();
    for c in chars.iter().copied().map(u32::from) {
        match out.last_mut() {
            Some((_, last)) if *last + 1 == c => *last = c,
            _ => out.push((c, c)),
        }
    }
    out
}

fn sweep(variant: PreTokenizer, expressions: &[&str], contexts: &[&str]) {
    let oracle = Oracle::new(variant, expressions);
    let mut want: Vec<char> = NEWER
        .iter()
        // To the others, a mark is one more character that is no letter.
        .filter(|(class, ..)| *class != 'M' || variant == Qwen35)
        .flat_map(|&(_, first, last)| first..=last)
        .map(|c| char::from_u32(c).unwrap())
        .collect();
    if oracle.folds_long_s {
        want.push('\u{17f}');
    }
    want.sort_unstable();
    assert_eq!(
        ranges(&disagreements(&oracle, contexts))
            .iter()
            .map(|(a, b)| format!("{a:X}..{b:X}"))
            .collect::<Vec<_>>(),
        ranges(&want)
            .iter()
            .map(|(a, b)| format!("{a:X}..{b:X}"))
            .collect::<Vec<_>>(),
        "{variant:?}: the engine disagrees on other code points than those listed"
    );
}

/// The sweep shows only that Scribe and the engine differ on these. This shows
/// what Scribe does: the same as with U+0378, which no version assigns.
#[test]
fn the_newer_code_points_split_like_an_unassigned_one() {
    const UNASSIGNED: char = '\u{378}';
    let newer = NEWER.iter().flat_map(|&(_, first, last)| first..=last);
    for c in newer.map(|c| char::from_u32(c).unwrap()) {
        for context in CONTEXTS.iter().chain(&["{}"]) {
            let parts: Vec<&str> = context.split("{}").collect();
            let text = parts.join(&c.to_string());
            let expected = parts.join(&UNASSIGNED.to_string());
            for variant in [Qwen2, Qwen35, Llama3, Smollm, Gpt2] {
                let ours = pre_tokenize(variant, &text).map(|word| word.chars().count());
                let theirs = pre_tokenize(variant, &expected).map(|word| word.chars().count());
                assert!(
                    ours.eq(theirs),
                    "{variant:?}: U+{:04X} in {context:?}",
                    u32::from(c)
                );
            }
        }
    }
}

// One test per expression, so that they run at the same time.
#[test]
fn the_sweep_splits_like_the_qwen2_expression() {
    sweep(Qwen2, &[QWEN2], CONTEXTS);
}
#[test]
fn the_sweep_splits_like_the_qwen35_expression() {
    sweep(Qwen35, &[QWEN35], CONTEXTS);
}
#[test]
fn the_sweep_splits_like_the_llama3_expression() {
    sweep(Llama3, &[LLAMA3], CONTEXTS);
}
#[test]
fn the_sweep_splits_like_the_smollm_expressions() {
    sweep(Smollm, &[DIGIT, GPT2], CONTEXTS);
}
#[test]
fn the_sweep_splits_like_the_gpt2_expression() {
    sweep(Gpt2, &[GPT2], CONTEXTS);
}
// These differ from the ones above only in the contractions.
#[test]
fn the_sweep_splits_like_the_original_qwen2_expression() {
    sweep(Qwen2, &[QWEN2_ORIGINAL], CONTEXTS_OF_CONTRACTIONS);
}
#[test]
fn the_sweep_splits_like_the_original_qwen35_expression() {
    sweep(Qwen35, &[QWEN35_ORIGINAL], CONTEXTS_OF_CONTRACTIONS);
}
#[test]
fn the_sweep_splits_like_the_original_llama3_expression() {
    sweep(Llama3, &[LLAMA3_ORIGINAL], CONTEXTS_OF_CONTRACTIONS);
}
