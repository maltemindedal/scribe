//! The real vocabularies against the ids that llama.cpp gives
//! (`docs/tokenizer.md`), as far as that is possible without a pre-tokenizer.
//!
//! - Every golden line shows where llama.cpp cut the text: at the special ids,
//!   with the bytes of the other ids between them. The partition must be the
//!   same.
//! - A text that is only special tokens and runs of ASCII letters has the same
//!   ids whatever splits it into words, because a run of letters is one word
//!   for every pre-tokenizer in this crate. Its ids must be the same.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "test code: a failed unwrap is the test failing"
)]

use std::collections::HashMap;
use std::path::PathBuf;

use gguf::GgufHeader;
use tokenizer::{Bpe, Error, Fragment, Tokenizer, Vocab};

fn repo_root() -> PathBuf {
    std::env::var_os("CARGO_MANIFEST_DIR")
        .map_or_else(|| env!("CARGO_MANIFEST_DIR").into(), PathBuf::from)
        .join("../..")
}

fn load(stem: &str) -> Result<Tokenizer, Error> {
    let models =
        std::env::var_os("SCRIBE_MODELS").map_or_else(|| repo_root().join("models"), PathBuf::from);
    let path = models.join(format!("{stem}.gguf"));
    let header = GgufHeader::open(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    Tokenizer::from_gguf(&header.parsed().unwrap())
}

/// One line of `<model>.jsonl`.
struct Golden {
    text: String,
    ids: Vec<u32>,
    add_special: bool,
    parse_special: bool,
}

/// The generator writes one shape of line only, so this reads only that.
fn golden(line: &str) -> Golden {
    let rest = line.strip_prefix(r#"{"text": ""#).unwrap();
    let (text, rest) = string(rest);
    let rest = rest.strip_prefix(r#", "ids": ["#).unwrap();
    let (ids, flags) = rest.split_once(']').unwrap();
    let flag = |name: &str| flags.contains(&format!(r#""{name}": true"#));
    assert_eq!(flags.matches(": ").count(), 2, "{line}");
    Golden {
        text,
        ids: ids
            .split(", ")
            .filter(|id| !id.is_empty())
            .map(|id| id.parse().unwrap())
            .collect(),
        add_special: flag("add_special"),
        parse_special: flag("parse_special"),
    }
}

/// Decodes a JSON string up to its closing quote, and returns the rest.
fn string(mut rest: &str) -> (String, &str) {
    let mut units = Vec::new();
    loop {
        let c = rest.chars().next().unwrap();
        rest = &rest[c.len_utf8()..];
        match c {
            '"' => return (String::from_utf16(&units).unwrap(), rest),
            '\\' => {
                let escape = rest.as_bytes()[0];
                rest = &rest[1..];
                units.push(match escape {
                    b'u' => {
                        let (hex, after) = rest.split_at(4);
                        rest = after;
                        u16::from_str_radix(hex, 16).unwrap()
                    }
                    b'n' => 0x0a,
                    b't' => 0x09,
                    b'r' => 0x0d,
                    b'b' => 0x08,
                    b'f' => 0x0c,
                    b'"' | b'\\' | b'/' => escape.into(),
                    other => panic!("escape {other}"),
                });
            }
            c => units.extend(c.encode_utf16(&mut [0; 2]).iter()),
        }
    }
}

/// GPT-2's alphabet, from its characters back to the bytes.
fn byte_alphabet() -> HashMap<char, u8> {
    let printable = |b: u8| matches!(b, b'!'..=b'~' | 0xa1..=0xac | 0xae..=0xff);
    let mut others = 0x100..;
    (0..=u8::MAX)
        .map(|b| {
            let code = if printable(b) {
                b.into()
            } else {
                others.next().unwrap()
            };
            (char::from_u32(code).unwrap(), b)
        })
        .collect()
}

#[derive(Debug, PartialEq)]
enum Piece {
    Bytes(Vec<u8>),
    Token(u32),
}

/// Where llama.cpp cut the text, read from its ids. `special` has the texts of
/// the tokens that it cuts at.
fn cuts(
    vocab: &Vocab,
    alphabet: &HashMap<char, u8>,
    special: &[&str],
    golden: &Golden,
) -> Vec<Piece> {
    let mut pieces = Vec::new();
    for &id in &golden.ids {
        let text = vocab.text(id).unwrap();
        if special.contains(&text) {
            pieces.push(Piece::Token(id));
            continue;
        }
        let bytes = text.chars().map(|c| alphabet[&c]);
        if let Some(Piece::Bytes(last)) = pieces.last_mut() {
            last.extend(bytes);
        } else {
            pieces.push(Piece::Bytes(bytes.collect()));
        }
    }
    pieces
}

/// The merges of one word of ASCII letters, by trying every pair each time.
fn merge(bpe: &Bpe, word: &str) -> Vec<u32> {
    let mut ids: Vec<u32> = word
        .chars()
        .map(|c| bpe.vocab().id(&c.to_string()).unwrap())
        .collect();
    while let Some((at, merge)) = (1..ids.len())
        .filter_map(|i| Some((i, bpe.merge(ids[i - 1], ids[i])?)))
        .min_by_key(|(i, merge)| (merge.rank, *i))
    {
        ids[at - 1] = merge.id;
        ids.remove(at);
    }
    ids
}

/// Whether `text` is only these special texts and runs of ASCII letters. The
/// texts are written in this file, so that a wrong partition cannot take a
/// line out of the comparison.
fn needs_no_pre_tokenizer(text: &str, special: &[&str]) -> bool {
    let mut parts = vec![text];
    for s in special {
        parts = parts.into_iter().flat_map(|p| p.split(s)).collect();
    }
    parts
        .iter()
        .all(|part| part.bytes().all(|b| b.is_ascii_alphabetic()))
}

struct Model {
    stem: &'static str,
    /// Texts in the corpus that are control tokens of this model.
    control: &'static [&'static str],
    user_defined: &'static [&'static str],
    /// Lines whose ids are compared, and how many of them have a special token.
    compared: usize,
    with_special: usize,
    /// What llama.cpp's `llama_vocab_is_eog` is true for.
    end_of_generation: &'static [u32],
    never_sample: std::ops::Range<u32>,
    /// Bytes without a token. llama.cpp leaves them out of the ids.
    no_token: &'static [u8],
}

const MODELS: &[Model] = &[
    Model {
        stem: "Qwen3-0.6B-Q8_0",
        control: &[
            "<|endoftext|>",
            "<|im_start|>",
            "<|im_end|>",
            "<|vision_start|>",
            "<|fim_prefix|>",
            "</s>",
        ],
        user_defined: &["<think>", "</think>", "<tool_call>", "</tool_call>"],
        compared: 102,
        with_special: 54,
        end_of_generation: &[128247, 151643, 151645, 151662, 151663, 151664],
        never_sample: 151_669..151_936,
        no_token: &[],
    },
    Model {
        stem: "SmolLM2-135M-Instruct-Q8_0",
        control: &[
            "<|endoftext|>",
            "<|im_start|>",
            "<|im_end|>",
            "<repo_name>",
            "<file_sep>",
            "<jupyter_start>",
        ],
        user_defined: &[],
        compared: 70,
        with_special: 22,
        end_of_generation: &[0, 2, 4],
        never_sample: 0..0,
        no_token: &[
            0x04, 0x06, 0x13, 0x14, 0x16, 0x1d, 0xc0, 0xc1, 0xf1, 0xf2, 0xf5, 0xf6, 0xf7, 0xf8,
            0xf9, 0xfa, 0xfb, 0xfc, 0xfd, 0xfe, 0xff,
        ],
    },
];

fn check(model: &Model) {
    let Tokenizer::Bpe(bpe) = load(model.stem).unwrap() else {
        panic!("{} is not BPE", model.stem);
    };
    let vocab = bpe.vocab();
    assert_eq!(vocab.end_of_generation(), model.end_of_generation);
    assert!(
        vocab
            .never_sample()
            .iter()
            .copied()
            .eq(model.never_sample.clone())
    );

    let alphabet = byte_alphabet();
    let mut no_token: Vec<u8> = alphabet
        .iter()
        .filter(|(c, _)| vocab.id(&c.to_string()).is_none())
        .map(|(_, b)| *b)
        .collect();
    no_token.sort_unstable();
    assert_eq!(no_token, model.no_token);

    let path = repo_root().join(format!("tests/golden/tokenizer/{}.jsonl", model.stem));
    let (mut lines, mut compared, mut with_special) = (0, 0, 0);
    for line in std::fs::read_to_string(path).unwrap().lines() {
        let golden = golden(line);
        let mut special = model.user_defined.to_vec();
        if golden.parse_special {
            special.extend(model.control);
        }
        let fragments = vocab.partition(&golden.text, golden.parse_special);
        // `add_special` adds nothing for either model, so this is also the
        // test that they get no BOS.
        let bos = vocab
            .bos()
            .filter(|_| golden.add_special && vocab.add_bos());
        let eos = vocab
            .eos()
            .filter(|_| golden.add_special && vocab.add_eos());

        let mut ours: Vec<Piece> = Vec::new();
        ours.extend(bos.map(Piece::Token));
        ours.extend(fragments.iter().map(|fragment| match *fragment {
            Fragment::Text(text) => {
                Piece::Bytes(text.bytes().filter(|b| !no_token.contains(b)).collect())
            }
            Fragment::Token(id) => Piece::Token(id),
        }));
        ours.retain(|piece| *piece != Piece::Bytes(Vec::new()));
        ours.extend(eos.map(Piece::Token));
        assert_eq!(ours, cuts(vocab, &alphabet, &special, &golden), "{line}");
        lines += 1;

        if !needs_no_pre_tokenizer(&golden.text, &special) {
            continue;
        }
        let mut ids: Vec<u32> = bos.into_iter().collect();
        for fragment in &fragments {
            match *fragment {
                Fragment::Text(word) => ids.extend(merge(&bpe, word)),
                Fragment::Token(id) => ids.push(id),
            }
        }
        ids.extend(eos);
        assert_eq!(ids, golden.ids, "{line}");
        compared += 1;
        with_special += usize::from(special.iter().any(|s| golden.text.contains(s)));
    }
    println!(
        "goldens model={} partitions={lines} ids={compared} ids_with_special={with_special}",
        model.stem
    );
    // Exact, so that the rule cannot lose lines when the corpus grows. A text
    // added to the corpus can raise the last two.
    assert_eq!(lines % 4, 0);
    assert!(lines >= 4 * 936, "{lines}");
    assert_eq!(compared, model.compared);
    assert_eq!(with_special, model.with_special);
}

#[test]
#[ignore = "needs the CI models under models/ or $SCRIBE_MODELS"]
fn vocabularies_match_the_llama_cpp_goldens() {
    for model in MODELS {
        check(model);
    }
    for stem in ["stories15M-q8_0", "stories260K"] {
        assert_eq!(load(stem).unwrap_err(), Error::SentencePieceNotSupported);
    }
}
