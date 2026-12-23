//! Writes small GGUF headers, so a test can load a vocabulary that differs
//! from a valid one in one place. Also reads the strings of the golden files.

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
