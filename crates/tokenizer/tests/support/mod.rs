//! Writes small GGUF headers, so a test can load a vocabulary that differs
//! from a valid one in one place. Also reads the strings of the golden files,
//! and draws random texts. The tests of `cli` use this file too.

#![allow(dead_code, reason = "each test file uses a part of this module")]
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test code: a panic is the test failing"
)]

use gguf::Gguf;
use tokenizer::{Error, Tokenizer};

pub const NORMAL: i32 = 1;
pub const UNKNOWN: i32 = 2;
pub const CONTROL: i32 = 3;
pub const USER_DEFINED: i32 = 4;
pub const UNUSED: i32 = 5;
pub const BYTE: i32 = 6;

#[derive(Clone)]
pub enum Meta {
    U32(u32),
    I32(i32),
    Bool(bool),
    Str(String),
    Strings(Vec<String>),
    I32s(Vec<i32>),
    F32s(Vec<f32>),
}

pub fn text(value: &str) -> Meta {
    Meta::Str(value.to_owned())
}

pub fn texts(values: &[&str]) -> Meta {
    Meta::Strings(values.iter().map(|v| (*v).to_owned()).collect())
}

#[derive(Clone)]
pub struct Header(Vec<(String, Meta)>);

impl Header {
    /// A `gpt2` vocabulary with these texts and token types, and no merges.
    pub fn bpe(pre: &str, tokens: &[(&str, i32)]) -> Self {
        let (names, types): (Vec<&str>, Vec<i32>) = tokens.iter().copied().unzip();
        Header(Vec::new())
            .set("model", text("gpt2"))
            .set("pre", text(pre))
            .set("tokens", texts(&names))
            .set("token_type", Meta::I32s(types))
            .set("merges", texts(&[]))
    }

    /// A vocabulary with a token for each byte, whose id is the byte, then the
    /// results of `merges` in their order, then `more`. A merge is two texts in
    /// the byte alphabet with a space between them.
    pub fn bytes(pre: &str, merges: &[&str], more: &[(&str, i32)]) -> Self {
        let mut tokens: Vec<(String, i32)> = byte_alphabet()
            .iter()
            .map(|c| (c.to_string(), NORMAL))
            .collect();
        for merge in merges {
            let (left, right) = merge.split_once(' ').expect("a merge has a space");
            let joined = format!("{left}{right}");
            if tokens.iter().all(|(text, _)| *text != joined) {
                tokens.push((joined, NORMAL));
            }
        }
        tokens.extend(more.iter().map(|&(text, kind)| (text.to_owned(), kind)));
        let tokens: Vec<(&str, i32)> = tokens.iter().map(|(t, kind)| (&**t, *kind)).collect();
        Self::bpe(pre, &tokens).set("merges", texts(merges))
    }

    /// Adds or replaces a `tokenizer.ggml.` key.
    pub fn set(self, key: &str, value: Meta) -> Self {
        self.set_key(&format!("tokenizer.ggml.{key}"), value)
    }

    pub fn set_key(mut self, key: &str, value: Meta) -> Self {
        self.0.retain(|(k, _)| k != key);
        self.0.push((key.to_owned(), value));
        self
    }

    /// Removes a `tokenizer.ggml.` key, which must be there.
    pub fn without(mut self, key: &str) -> Self {
        let before = self.0.len();
        self.0
            .retain(|(k, _)| *k != format!("tokenizer.ggml.{key}"));
        assert_eq!(self.0.len(), before - 1, "{key}");
        self
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend(3u32.to_le_bytes());
        out.extend(0u64.to_le_bytes());
        out.extend((self.0.len() as u64).to_le_bytes());
        let string = |out: &mut Vec<u8>, s: &str| {
            out.extend((s.len() as u64).to_le_bytes());
            out.extend(s.as_bytes());
        };
        let array = |out: &mut Vec<u8>, elem: u32, len: usize| {
            out.extend(9u32.to_le_bytes());
            out.extend(elem.to_le_bytes());
            out.extend((len as u64).to_le_bytes());
        };
        for (key, value) in &self.0 {
            string(&mut out, key);
            match value {
                Meta::U32(v) => {
                    out.extend(4u32.to_le_bytes());
                    out.extend(v.to_le_bytes());
                }
                Meta::I32(v) => {
                    out.extend(5u32.to_le_bytes());
                    out.extend(v.to_le_bytes());
                }
                Meta::Bool(v) => {
                    out.extend(7u32.to_le_bytes());
                    out.push(u8::from(*v));
                }
                Meta::Str(v) => {
                    out.extend(8u32.to_le_bytes());
                    string(&mut out, v);
                }
                Meta::Strings(v) => {
                    array(&mut out, 8, v.len());
                    v.iter().for_each(|s| string(&mut out, s));
                }
                Meta::I32s(v) => {
                    array(&mut out, 5, v.len());
                    v.iter().for_each(|x| out.extend(x.to_le_bytes()));
                }
                Meta::F32s(v) => {
                    array(&mut out, 6, v.len());
                    v.iter().for_each(|x| out.extend(x.to_le_bytes()));
                }
            }
        }
        out
    }

    pub fn load(&self) -> Result<Tokenizer, Error> {
        let bytes = self.encode();
        Tokenizer::from_gguf(&Gguf::parse(&bytes).expect("the header is valid GGUF"))
    }
}

/// GPT-2's alphabet by its definition: a printable byte of Latin-1 is its own
/// character, and the others get the characters from U+0100 on, in order.
pub fn byte_alphabet() -> [char; 256] {
    let mut others = '\u{100}'..;
    std::array::from_fn(|b| match b {
        0x21..=0x7e | 0xa1..=0xac | 0xae..=0xff => char::from(b as u8),
        _ => others.next().expect("there are enough characters"),
    })
}

/// SplitMix64 with a fixed seed, so that a failure repeats.
pub struct Random(pub u64);

impl Random {
    pub fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) % n as u64) as usize
    }

    pub fn pick<T: Copy>(&mut self, from: &[T]) -> T {
        from[self.below(from.len())]
    }

    /// Up to 40 parts: any code point, one of a common script, whitespace,
    /// punctuation, a control character, or one of `texts`.
    pub fn text(&mut self, texts: &[&str]) -> String {
        let mut out = String::new();
        for _ in 0..self.below(41) {
            let (first, count) = match self.below(12) {
                0 => (0, 0x11_0000),
                1 => (0, 0x20),
                2 => (0x80, 0x780),
                3 => (0x300, 0x70),
                4 => (0x4e00, 0x5200),
                5 => (0x1f300, 0x400),
                6 | 7 => (0x20, 0x5f),
                8 => {
                    out.push_str(
                        self.pick(&[" ", "  ", "\n", "\r\n", "\t", "\u{a0}", "'s", "'LL"]),
                    );
                    continue;
                }
                9 if !texts.is_empty() => {
                    out.push_str(self.pick(texts));
                    continue;
                }
                _ => (0x61, 26),
            };
            // `None` for a surrogate.
            out.extend(char::from_u32((first + self.below(count)) as u32));
        }
        out
    }
}

/// Decodes a JSON string up to its closing quote, and returns the rest.
pub fn json_string(mut rest: &str) -> (String, &str) {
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
