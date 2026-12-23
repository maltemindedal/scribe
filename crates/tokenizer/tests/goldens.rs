//! `Tokenizer::encode` on real vocabularies against the ids that llama.cpp
//! gives (`docs/tokenizer.md`), and `decode` back to the text: every line of
//! the goldens, the sweep over all code points of planes 0 to 3, and random
//! texts. Only the first test needs the models.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "test code: a failed unwrap is the test failing"
)]

mod support;

use std::path::PathBuf;
use std::thread;

use gguf::GgufHeader;
use support::{Random, byte_alphabet};
use tokenizer::{Error, Fragment, Tokenizer};

fn repo_root() -> PathBuf {
    std::env::var_os("CARGO_MANIFEST_DIR")
        .map_or_else(|| env!("CARGO_MANIFEST_DIR").into(), PathBuf::from)
        .join("../..")
}

fn golden_file(name: &str) -> String {
    let path = repo_root().join("tests/golden/tokenizer").join(name);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn load(stem: &str) -> Result<Tokenizer, Error> {
    let models =
        std::env::var_os("SCRIBE_MODELS").map_or_else(|| repo_root().join("models"), PathBuf::from);
    let path = models.join(format!("{stem}.gguf"));
    let header = GgufHeader::open(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    Tokenizer::from_gguf(&header.parsed().unwrap())
}

/// `add_special` and `parse_special`, in the order in which the generator
/// writes the four lines of a text.
const FLAGS: [(bool, bool); 4] = [(false, false), (false, true), (true, false), (true, true)];

/// One line of `<model>.jsonl`.
#[derive(Debug)]
struct Golden {
    text: String,
    flags: (bool, bool),
    ids: Vec<u32>,
}

/// The generator writes one shape of line only, so this reads only that.
fn golden(line: &str) -> Golden {
    let rest = line.strip_prefix(r#"{"text": ""#).unwrap();
    let (text, rest) = support::json_string(rest);
    let rest = rest.strip_prefix(r#", "ids": ["#).unwrap();
    let (ids, flags) = rest.split_once(']').unwrap();
    let flags = FLAGS.into_iter().find(|(add, parse)| {
        flags == format!(r#", "add_special": {add}, "parse_special": {parse}}}"#)
    });
    Golden {
        text,
        flags: flags.unwrap(),
        ids: ids
            .split(", ")
            .filter(|id| !id.is_empty())
            .map(|id| id.parse().unwrap())
            .collect(),
    }
}

/// The lines of a golden file, or why they are not every text of the corpus
/// with all four combinations of the flags, in order.
fn goldens(file: &str, corpus: &str) -> Result<Vec<Golden>, String> {
    let texts = corpus.lines().map(|line| {
        let (_, text) = line.split_once(r#", "text": ""#).unwrap();
        support::json_string(text).0
    });
    let mut wanted = texts.flat_map(|text| FLAGS.map(|flags| (text.clone(), flags)));
    let lines: Vec<Golden> = file.lines().map(golden).collect();
    for (i, line) in lines.iter().enumerate() {
        let want = wanted.next().ok_or("more lines than the corpus needs")?;
        if (&line.text, line.flags) != (&want.0, want.1) {
            return Err(format!("line {} is not {want:?}", i + 1));
        }
    }
    match wanted.next() {
        Some(want) => Err(format!("{want:?} is missing")),
        None => Ok(lines),
    }
}

/// The code points of planes 0 to 3 without the surrogates, in blocks of 256.
fn blocks() -> impl Iterator<Item = u32> {
    (0..0xd800).chain(0xe000..0x4_0000).step_by(256)
}

/// The two hashes of each block, or why a block is missing.
fn sweep(file: &str) -> Result<Vec<(u32, [u64; 2])>, String> {
    let mut lines = file.lines();
    let read = blocks().map(|start| {
        let line = lines.next().ok_or(format!("no line for {start:05X}"))?;
        let hex = |s: &str| u64::from_str_radix(s, 16).unwrap();
        match line.split(' ').collect::<Vec<_>>()[..] {
            [first, alone, context] if first == format!("{start:05X}") => {
                Ok((start, [hex(alone), hex(context)]))
            }
            _ => Err(format!("{line:?} is not the line for {start:05X}")),
        }
    });
    let read = read.collect::<Result<Vec<_>, _>>()?;
    match lines.next() {
        Some(line) => Err(format!("{line:?} is one line too many")),
        None => Ok(read),
    }
}

/// FNV-1a 64 of the number of ids and the ids, for each text.
fn hash(texts: impl Iterator<Item = String>, tokenizer: &Tokenizer) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325;
    for text in texts {
        let ids = tokenizer.encode(&text, false, false);
        for value in [ids.len() as u32].iter().chain(&ids) {
            for byte in value.to_le_bytes() {
                hash = (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
            }
        }
    }
    hash
}

struct Model {
    stem: &'static str,
    /// Ids from issue #13 and #16.
    known: &'static [(&'static str, &'static [u32])],
    /// Special tokens, which the random texts have too.
    special: &'static [&'static str],
    /// What llama.cpp's `llama_vocab_is_eog` is true for.
    end_of_generation: &'static [u32],
    never_sample: std::ops::Range<u32>,
    /// What [`bytes_without_a_token`] finds.
    no_token: &'static [u8],
    /// How many texts of the corpus, and of the random ones, have such a byte.
    /// [`loses_bytes`] checks that nothing else is lost.
    corpus_with_loss: usize,
    random_with_loss: usize,
}

const MODELS: &[Model] = &[
    Model {
        stem: "Qwen3-0.6B-Q8_0",
        known: &[
            ("Hello, world!", &[9707, 11, 1879, 0]),
            ("1234567890", &[16, 17, 18, 19, 20, 21, 22, 23, 24, 15]),
        ],
        special: &[
            "<|im_start|>",
            "<|im_end|>",
            "</s>",
            "<think>",
            "[PAD151669]",
        ],
        end_of_generation: &[128247, 151643, 151645, 151662, 151663, 151664],
        never_sample: 151_669..151_936,
        no_token: &[],
        corpus_with_loss: 0,
        random_with_loss: 0,
    },
    Model {
        stem: "SmolLM2-135M-Instruct-Q8_0",
        known: &[],
        special: &["<|im_start|>", "<|im_end|>", "<repo_name>"],
        end_of_generation: &[0, 2, 4],
        never_sample: 0..0,
        no_token: &[
            0x04, 0x06, 0x13, 0x14, 0x16, 0x1d, 0xc0, 0xc1, 0xf1, 0xf2, 0xf5, 0xf6, 0xf7, 0xf8,
            0xf9, 0xfa, 0xfb, 0xfc, 0xfd, 0xfe, 0xff,
        ],
        corpus_with_loss: 8,
        random_with_loss: 2935,
    },
];

/// The bytes that have no token in the vocabulary. llama.cpp leaves them out of
/// the ids, so `decode` cannot give them back.
fn bytes_without_a_token(tokenizer: &Tokenizer) -> Vec<u8> {
    let bytes = (0..=u8::MAX).zip(byte_alphabet());
    bytes
        .filter(|(_, character)| tokenizer.vocab().id(&character.to_string()).is_none())
        .map(|(byte, _)| byte)
        .collect()
}

/// Requires that `ids` decode to `text`, except for the bytes in `lost`, of
/// which every single one is gone. Returns whether the text has any.
fn loses_bytes(tokenizer: &Tokenizer, ids: &[u32], text: &str, lost: &[u8]) -> bool {
    let mut want = text.as_bytes().to_vec();
    want.retain(|byte| !lost.contains(byte));
    assert_eq!(tokenizer.decode(ids).unwrap(), want, "{text:?}");
    want.len() < text.len()
}

impl Model {
    fn check_vocab(&self, tokenizer: &Tokenizer) {
        let vocab = tokenizer.vocab();
        assert_eq!(bytes_without_a_token(tokenizer), self.no_token);
        assert_eq!(vocab.end_of_generation(), self.end_of_generation);
        assert!(
            vocab
                .never_sample()
                .iter()
                .copied()
                .eq(self.never_sample.clone())
        );
    }

    fn check_lines(&self, tokenizer: &Tokenizer) {
        for (text, ids) in self.known {
            assert_eq!(tokenizer.encode(text, false, false), *ids, "{text:?}");
        }
        let file = golden_file(&format!("{}.jsonl", self.stem));
        let lines = goldens(&file, &golden_file("corpus.jsonl")).unwrap();
        let (mut with_special, mut with_loss) = (0, 0);
        let lost = bytes_without_a_token(tokenizer);
        for line in &lines {
            let (add_special, parse_special) = line.flags;
            let ids = tokenizer.encode(&line.text, add_special, parse_special);
            assert_eq!(ids, line.ids, "{line:?}");
            with_loss += usize::from(loses_bytes(tokenizer, &ids, &line.text, &lost));
            let fragments = tokenizer.vocab().partition(&line.text, parse_special);
            with_special += usize::from(fragments.iter().any(|f| matches!(f, Fragment::Token(_))));
        }
        println!(
            "goldens model={} lines={} with_special={with_special} with_loss={with_loss}",
            self.stem,
            lines.len()
        );
        assert!(lines.len() >= 4 * 936, "{}", lines.len());
        assert!(with_special > 0);
        // Four lines for each text.
        assert_eq!(with_loss, 4 * self.corpus_with_loss);
    }

    /// Every code point alone, and in the text of the generator.
    fn check_sweep(&self, tokenizer: &Tokenizer, blocks: &[(u32, [u64; 2])]) {
        for &(start, want) in blocks {
            let chars = || (start..start + 256).filter_map(char::from_u32);
            assert_eq!(chars().count(), 256);
            let alone = hash(chars().map(String::from), tokenizer);
            let context = hash(chars().map(|c| format!("x{c}y  {c}'s")), tokenizer);
            assert_eq!([alone, context], want, "{} block {start:05X}", self.stem);
        }
    }

    fn check_random_texts(&self, tokenizer: &Tokenizer) {
        let mut random = Random(135);
        let lost = bytes_without_a_token(tokenizer);
        let mut with_loss = 0;
        for _ in 0..5000 {
            let text = random.text(self.special);
            for (add_special, parse_special) in FLAGS {
                let ids = tokenizer.encode(&text, add_special, parse_special);
                with_loss += usize::from(loses_bytes(tokenizer, &ids, &text, &lost));
            }
        }
        println!("random texts model={} with_loss={with_loss}", self.stem);
        // Every text is encoded with four combinations of flags.
        assert_eq!(with_loss, 4 * self.random_with_loss);
    }
}

#[test]
#[ignore = "needs the CI models under models/ or $SCRIBE_MODELS"]
fn vocabularies_match_the_llama_cpp_goldens() {
    thread::scope(|scope| {
        for model in MODELS {
            scope.spawn(move || {
                let tokenizer = load(model.stem).unwrap();
                model.check_vocab(&tokenizer);
                let blocks = sweep(&golden_file(&format!("{}.sweep.txt", model.stem))).unwrap();
                assert_eq!(blocks.len(), 1016);
                let tokenizer = &tokenizer;
                thread::scope(|scope| {
                    scope.spawn(|| model.check_lines(tokenizer));
                    scope.spawn(|| model.check_random_texts(tokenizer));
                    for part in blocks.chunks(blocks.len().div_ceil(2)) {
                        scope.spawn(|| model.check_sweep(tokenizer, part));
                    }
                });
                println!(
                    "goldens model={} code_points={}",
                    model.stem,
                    blocks.len() * 256
                );
            });
        }
    });
    for stem in ["stories15M-q8_0", "stories260K"] {
        assert_eq!(load(stem).unwrap_err(), Error::SentencePieceNotSupported);
    }
}

/// So that the test above cannot pass on a part of the files.
#[test]
fn a_missing_golden_line_is_an_error() {
    let corpus = golden_file("corpus.jsonl");
    for model in MODELS {
        let file = golden_file(&format!("{}.jsonl", model.stem));
        assert_eq!(
            goldens(&file, &corpus).unwrap().len(),
            4 * corpus.lines().count()
        );
        let lines: Vec<&str> = file.lines().collect();
        for gone in [0, 1, 1001, lines.len() - 1] {
            let mut rest = lines.clone();
            rest.remove(gone);
            goldens(&rest.join("\n"), &corpus).unwrap_err();
        }
        let mut twice = lines.clone();
        twice.push(lines[lines.len() - 1]);
        goldens(&twice.join("\n"), &corpus).unwrap_err();

        let file = golden_file(&format!("{}.sweep.txt", model.stem));
        assert_eq!(sweep(&file).unwrap().len(), 1016);
        let lines: Vec<&str> = file.lines().collect();
        for gone in [0, 500, 1015] {
            let mut rest = lines.clone();
            rest.remove(gone);
            sweep(&rest.join("\n")).unwrap_err();
        }
    }
}
